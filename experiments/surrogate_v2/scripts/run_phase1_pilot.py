"""Phase 1 pilot & config freeze for surrogate v2 (dual-enemy net_durability_margin)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from experiments.surrogate_v1.config import BudgetAllocation, PrimaryConfig
from experiments.surrogate_v1.seeds import default_seed_plan
from experiments.surrogate_v1.terrains import TerrainFamily
from experiments.surrogate_v2.config import FrozenExperimentConfigV2
from experiments.surrogate_v2.metrics import (
    aggregate_candidate_objectives_v2,
    hypervolume_2d,
    igd_plus,
    pareto_front_indices,
    spearman_rho,
)
from experiments.surrogate_v2.placement_grid import (
    default_placement_grid_v2,
    sample_feasible_team0_placements,
)
from experiments.surrogate_v2.runner import (
    EvaluationTaskV2,
    run_parallel_v2_evaluations,
)

CONFIRMATORY_FAMILIES: tuple[TerrainFamily, ...] = (
    "hills_cover",
    "ridge_flank",
    "asymmetric_highground",
    "valley_scattered_cover",
)
OOD_FAMILIES: tuple[TerrainFamily, ...] = (
    "chokepoint_ood",
    "terraced_fortress_ood",
)
ALL_FAMILIES: tuple[TerrainFamily, ...] = (*CONFIRMATORY_FAMILIES, *OOD_FAMILIES)


def run_pilot_and_freeze(
    *,
    candidates_per_terrain: int = 200,
    seeds_per_formation: int = 6,
    max_workers: int = 8,
    frozen_path: Path = Path("experiments/surrogate_v2/frozen_config.json"),
    report_path: Path = Path("artifacts/surrogate_v2/phase1_frozen_pilot_report.json"),
) -> tuple[FrozenExperimentConfigV2, dict[str, Any]]:
    t0 = time.perf_counter()
    grid = default_placement_grid_v2()
    seed_plan = default_seed_plan(num_runs=36)
    comb_seeds = seed_plan.pilot_combat_seeds[:seeds_per_formation]
    rng = np.random.default_rng(20260211)

    all_pts: list[np.ndarray] = []
    per_terrain: dict[str, dict[str, Any]] = {}
    igd_stds: list[float] = []

    for family in ALL_FAMILIES:
        placements = sample_feasible_team0_placements(grid, candidates_per_terrain, rng)
        tasks_n = [
            EvaluationTaskV2(
                family,
                0,
                p,
                s,
                enemy_formation="north",
                max_ticks=80,
                stalemate_ticks=25,
            )
            for p in placements
            for s in comb_seeds
        ]
        tasks_s = [
            EvaluationTaskV2(
                family,
                0,
                p,
                s,
                enemy_formation="south",
                max_ticks=80,
                stalemate_ticks=25,
            )
            for p in placements
            for s in comb_seeds
        ]
        res_n = run_parallel_v2_evaluations(tasks_n, max_workers=max_workers)
        res_s = run_parallel_v2_evaluations(tasks_s, max_workers=max_workers)

        rows_n = [
            aggregate_candidate_objectives_v2(
                res_n[i * seeds_per_formation : (i + 1) * seeds_per_formation],
                max_ticks=80,
            )
            for i in range(candidates_per_terrain)
        ]
        rows_s = [
            aggregate_candidate_objectives_v2(
                res_s[i * seeds_per_formation : (i + 1) * seeds_per_formation],
                max_ticks=80,
            )
            for i in range(candidates_per_terrain)
        ]

        vn = np.array([r["net_durability_margin"] for r in rows_n], dtype=np.float64)
        vs = np.array([r["net_durability_margin"] for r in rows_s], dtype=np.float64)
        pts = np.column_stack((vn, vs))
        all_pts.append(pts)

        nd = pareto_front_indices(pts)
        nd_pts = pts[nd]
        rho = float(spearman_rho(vn, vs))

        # Estimate baseline IGD+ SD via 36 bootstrap sub-samples of size 100.
        brng = np.random.default_rng(31415)
        ref = (
            float(vn.min() - 0.1 * max(float(np.ptp(vn)), 1.0)),
            float(vs.min() - 0.1 * max(float(np.ptp(vs)), 1.0)),
        )
        full_hv = hypervolume_2d(pts, ref)
        boot_igds = []
        boot_rs50 = []
        boot_rs100 = []
        for _ in range(36):
            idx50 = brng.choice(candidates_per_terrain, size=50, replace=False)
            idx100 = brng.choice(
                candidates_per_terrain,
                size=min(100, candidates_per_terrain),
                replace=False,
            )
            sub_nd = pts[idx100][pareto_front_indices(pts[idx100])]
            boot_igds.append(igd_plus(sub_nd, nd_pts))
            boot_rs50.append(hypervolume_2d(pts[idx50], ref) / max(full_hv, 1e-12))
            boot_rs100.append(hypervolume_2d(pts[idx100], ref) / max(full_hv, 1e-12))
        igd_std = float(np.std(boot_igds, ddof=1))
        igd_stds.append(igd_std)

        per_terrain[family] = {
            "spearman_rho": rho,
            "nd_count": int(nd.size),
            "undecided_rate": float(
                0.5
                * (
                    np.mean([r["undecided_rate"] for r in rows_n])
                    + np.mean([r["undecided_rate"] for r in rows_s])
                )
            ),
            "stalemate_rate": float(
                0.5
                * (
                    np.mean([r["stalemate_rate"] for r in rows_n])
                    + np.mean([r["stalemate_rate"] for r in rows_s])
                )
            ),
            "rs50_hv_ratio": float(np.mean(boot_rs50)),
            "rs100_hv_ratio": float(np.mean(boot_rs100)),
            "pilot_igd_std": igd_std,
        }

    pooled = np.vstack(all_pts)
    min0, min1 = float(pooled[:, 0].min()), float(pooled[:, 1].min())
    max0, max1 = float(pooled[:, 0].max()), float(pooled[:, 1].max())
    span0 = max(max0 - min0, 1.0)
    span1 = max(max1 - min1, 1.0)
    ref_point = (min0 - 0.1 * span0, min1 - 0.1 * span1)
    pooled_rho = float(spearman_rho(pooled[:, 0], pooled[:, 1]))
    mean_igd_std = float(np.mean(igd_stds))

    frozen = FrozenExperimentConfigV2(
        max_ticks=80,
        stalemate_ticks=25,
        objectives=("net_durability_margin_vs_north", "net_durability_margin_vs_south"),
        objective_spearman_rho=pooled_rho,
        hypervolume_reference_point=ref_point,
        regret_normalization_min=(min0, min1),
        regret_normalization_max=(max0, max1),
        h3_noninferiority_delta=max(0.5 * mean_igd_std, 1e-4),
        primary=PrimaryConfig(
            infill_rule="uncertainty_aware",
            budget_allocation=BudgetAllocation(
                name="candidate_heavy",
                candidates_per_run=100,
                combat_seeds_per_candidate=seeds_per_formation * 2,
                initial_doe_candidates=25,
                batch_size=10,
            ),
            sensitivity_budget_allocation=BudgetAllocation(
                name="seed_heavy",
                candidates_per_run=60,
                combat_seeds_per_candidate=20,
                initial_doe_candidates=20,
                batch_size=5,
            ),
            bottleneck_channels_k=8,
            ensemble_size=5,
            runs_per_condition=36,
        ),
        terrain_families_confirmatory=CONFIRMATORY_FAMILIES,
        terrain_families_ood=OOD_FAMILIES,
        h1c_training_sizes=(100, 400, 1600),
        pilot_summary={
            "pilot_candidates": float(candidates_per_terrain * len(ALL_FAMILIES)),
            "pilot_trials": float(
                candidates_per_terrain * len(ALL_FAMILIES) * seeds_per_formation * 2
            ),
            "mean_undecided_rate": float(
                np.mean([v["undecided_rate"] for v in per_terrain.values()])
            ),
            "mean_stalemate_rate": float(
                np.mean([v["stalemate_rate"] for v in per_terrain.values()])
            ),
            "mean_spearman_rho": float(
                np.mean([v["spearman_rho"] for v in per_terrain.values()])
            ),
            "mean_nd_count": float(
                np.mean([v["nd_count"] for v in per_terrain.values()])
            ),
            "mean_rs50_hv_ratio": float(
                np.mean([v["rs50_hv_ratio"] for v in per_terrain.values()])
            ),
            "pilot_igd_std": mean_igd_std,
        },
    )
    frozen.save(frozen_path)

    elapsed = time.perf_counter() - t0
    report = {
        "elapsed_seconds": elapsed,
        "frozen_config_path": str(frozen_path),
        "per_terrain": per_terrain,
        "pooled_spearman_rho": pooled_rho,
        "hypervolume_reference_point": list(ref_point),
        "h3_noninferiority_delta": frozen.h3_noninferiority_delta,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return frozen, report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run v2 Phase 1 pilot and freeze config."
    )
    parser.add_argument("--candidates", type=int, default=200)
    parser.add_argument("--seeds-per-formation", type=int, default=6)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    frozen, report = run_pilot_and_freeze(
        candidates_per_terrain=args.candidates,
        seeds_per_formation=args.seeds_per_formation,
        max_workers=args.workers,
    )
    print(f"Frozen config saved ({report['elapsed_seconds']:.1f}s):")
    print(f"  objectives = {frozen.objectives}")
    print(f"  ref_point  = {frozen.hypervolume_reference_point}")
    print(f"  h3_delta   = {frozen.h3_noninferiority_delta:.6f}")
    for fam, info in report["per_terrain"].items():
        print(
            f"  {fam:24s} rho={info['spearman_rho']:+.3f} nd={info['nd_count']:2d} "
            f"rs50={info['rs50_hv_ratio']:.3f} stale={info['stalemate_rate'] * 100:4.1f}%"
        )


if __name__ == "__main__":
    main()
