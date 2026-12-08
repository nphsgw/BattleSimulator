"""Phase 1 pilot: select objectives, compute power & reference point, and freeze config."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import battlesim as bsm
from battlesim.contracts import BattleResult
from experiments.surrogate_v1.config import (
    BudgetAllocation,
    ExperimentBounds,
    FrozenExperimentConfig,
    PrimaryConfig,
)
from experiments.surrogate_v1.metrics import (
    aggregate_candidate_objectives,
    estimate_required_runs_wilcoxon,
    igd_plus,
    pareto_front_indices,
    spearman_rho,
)
from experiments.surrogate_v1.placement_grid import (
    default_placement_grid,
    sample_feasible_placements,
)
from experiments.surrogate_v1.runner import EvaluationTask, run_parallel_evaluations
from experiments.surrogate_v1.seeds import default_seed_plan
from experiments.surrogate_v1.terrains import TERRAIN_FAMILIES

_ROOT = Path(__file__).resolve().parents[3]

CANDIDATE_OBJECTIVES = (
    "win_rate",
    "survival_rate",
    "remaining_hp",
    "damage_dealt",
    "damage_avoided",
    "speed_neg_ticks",
    "force_exchange_ratio",
)


def main() -> None:
    t0 = time.perf_counter()
    grid = default_placement_grid()
    seed_plan = default_seed_plan(num_runs=36)
    pilot_seeds = seed_plan.pilot_combat_seeds[:12]
    rng = np.random.default_rng(20261106)

    tasks: list[EvaluationTask] = []
    candidate_keys: dict[tuple[str, tuple[int, int, int, int]], list[int]] = (
        defaultdict(list)
    )
    for fam in TERRAIN_FAMILIES["pilot"]:
        placements = sample_feasible_placements(grid, 200, rng, unique=True)
        for placement in placements:
            for combat_seed in pilot_seeds:
                tasks.append(
                    EvaluationTask(
                        terrain_family=fam,
                        terrain_seed=0,
                        placement=placement,
                        combat_seed=combat_seed,
                        scenario_family=fam,
                        max_ticks=80,
                        stalemate_ticks=25,
                    )
                )
                candidate_keys[(fam, placement.key())].append(combat_seed)

    output_path = _ROOT / "artifacts" / "surrogate_v1" / "pilot_v1.parquet"
    frame, results = run_parallel_evaluations(
        tasks,
        output=output_path,
        max_workers=8,
        chunk_size=64,
        manifest_extra={
            "phase": "phase1_pilot",
            "pilot_combat_seeds": list(pilot_seeds),
        },
    )
    export_issues = bsm.validate_export(output_path)
    result_issues = bsm.validate_results(results)
    if export_issues or result_issues:
        raise RuntimeError(
            f"pilot dataset validation failed: export={export_issues}, result={result_issues}"
        )

    # Group results by scenario_id (one scenario_id == one (terrain, placement)).
    by_scenario: dict[str, list[BattleResult]] = defaultdict(list)
    for res in results:
        by_scenario[res.scenario_id].append(res)

    aggregated = [
        aggregate_candidate_objectives(group, focal_team_id=0)
        for group in by_scenario.values()
    ]

    print(
        f"Pilot completed: {len(results)} trials across {len(aggregated)} candidates "
        f"in {time.perf_counter() - t0:.2f}s (rows={len(frame)})"
    )
    print(
        f"Mean win_rate={np.mean([r['win_rate'] for r in aggregated]):.3f}, "
        f"mean undecided_rate={np.mean([r['undecided_rate'] for r in aggregated]):.3f}"
    )

    # §4.4 objective pair selection: exclude rho > 0.7, pick most negative rho with trade-off.
    pair_stats: list[tuple[float, str, str, int]] = []
    for i, obj_a in enumerate(CANDIDATE_OBJECTIVES):
        va = np.array([row[obj_a] for row in aggregated], dtype=np.float64)
        for obj_b in CANDIDATE_OBJECTIVES[i + 1 :]:
            vb = np.array([row[obj_b] for row in aggregated], dtype=np.float64)
            rho = spearman_rho(va, vb)
            pts = np.column_stack([va, vb])
            nd_count = int(pareto_front_indices(pts).size)
            pair_stats.append((rho, obj_a, obj_b, nd_count))

    pair_stats.sort(key=lambda item: item[0])
    print("\nTop candidate objective pairs (sorted by Spearman rho):")
    for rho, a, b, nd_count in pair_stats[:10]:
        print(f"  ({a}, {b}): rho={rho:+.4f}, non-dominated={nd_count}")

    eligible = [item for item in pair_stats if item[0] <= 0.7 and item[3] >= 2]
    if not eligible:
        raise RuntimeError("No eligible objective pair met §4.4 criteria")
    chosen_rho, obj1, obj2, chosen_nd = eligible[0]
    print(
        f"\nSelected objectives (§4.4): ({obj1}, {obj2}) "
        f"rho={chosen_rho:+.4f}, non-dominated={chosen_nd}"
    )

    pts = np.column_stack(
        [
            np.array([row[obj1] for row in aggregated], dtype=np.float64),
            np.array([row[obj2] for row in aggregated], dtype=np.float64),
        ]
    )
    min_vals = pts.min(axis=0)
    max_vals = pts.max(axis=0)
    span = np.maximum(max_vals - min_vals, 1e-6)
    ref_point = (
        float(min_vals[0] - 0.1 * span[0]),
        float(min_vals[1] - 0.1 * span[1]),
    )

    # Pilot bootstrap estimate of IGD+ spread to seed H3 non-inferiority margin.
    # (Will be verified against baseline #5 pilot runs in Phase 3 before confirmatory runs.)
    ref_front = pts[pareto_front_indices(pts)]
    norm_ref = (ref_front - min_vals) / span
    boot_igds: list[float] = []
    boot_rng = np.random.default_rng(12345)
    for _ in range(100):
        idx = boot_rng.choice(len(pts), size=60, replace=False)
        sub = pts[idx]
        sub_nd = sub[pareto_front_indices(sub)]
        norm_sub = (sub_nd - min_vals) / span
        boot_igds.append(igd_plus(norm_sub, norm_ref))
    h3_delta = max(0.5 * float(np.std(boot_igds, ddof=1)), 1e-4)

    # §9.1 power calculation under Holm family size:
    # Confirmatory hypotheses: H1, H1b, H3 (test + val/train families = 4),
    # H1c (3 training sizes on test = 3), H4 (2 OOD families = 2) -> total family_size = 17.
    family_size = 17
    req_runs, achieved_power = estimate_required_runs_wilcoxon(
        target_a12=0.71,
        alpha=0.05,
        family_size=family_size,
        target_power=0.80,
        simulations=2000,
        seed=42,
    )
    final_runs = max(36, req_runs)
    print(
        f"Power calculation (family_size={family_size}, A12=0.71, power>=0.80): "
        f"required_runs={req_runs} (power={achieved_power:.3f}) -> frozen runs={final_runs}"
    )

    frozen = FrozenExperimentConfig(
        max_ticks=80,
        stalemate_ticks=25,
        bounds=ExperimentBounds(),
        objectives=(obj1, obj2),
        objective_spearman_rho=float(chosen_rho),
        hypervolume_reference_point=ref_point,
        regret_normalization_min=(float(min_vals[0]), float(min_vals[1])),
        regret_normalization_max=(float(max_vals[0]), float(max_vals[1])),
        regret_weight_count=21,
        regret_augmented_rho=0.05,
        h3_noninferiority_delta=float(h3_delta),
        primary=PrimaryConfig(
            infill_rule="uncertainty_aware",
            budget_allocation=BudgetAllocation(
                name="candidate_heavy",
                candidates_per_run=150,
                combat_seeds_per_candidate=4,
                initial_doe_candidates=30,
                batch_size=10,
            ),
            sensitivity_budget_allocation=BudgetAllocation(
                name="seed_heavy",
                candidates_per_run=50,
                combat_seeds_per_candidate=12,
                initial_doe_candidates=20,
                batch_size=5,
            ),
            bottleneck_channels_k=8,
            ensemble_size=5,
            runs_per_condition=final_runs,
            alpha=0.05,
            target_effect_a12=0.71,
            target_power=0.80,
        ),
        terrain_families_confirmatory=(
            *TERRAIN_FAMILIES["train"],
            *TERRAIN_FAMILIES["validation"],
            *TERRAIN_FAMILIES["test"],
        ),
        terrain_families_ood=TERRAIN_FAMILIES["ood"],
        h1c_training_sizes=(100, 400, 1600),
        pilot_summary={
            "pilot_trials": float(len(results)),
            "pilot_candidates": float(len(aggregated)),
            "mean_win_rate": float(np.mean([r["win_rate"] for r in aggregated])),
            "mean_undecided_rate": float(
                np.mean([r["undecided_rate"] for r in aggregated])
            ),
            "selected_pair_nd_count": float(chosen_nd),
            "power_family_size": float(family_size),
            "power_required_runs": float(req_runs),
            "power_achieved": float(achieved_power),
            "pilot_igd_std": float(np.std(boot_igds, ddof=1)),
        },
    )
    config_path = _ROOT / "experiments" / "surrogate_v1" / "frozen_config.json"
    frozen.save(config_path)
    print(f"\nFrozen config written to {config_path}")
    print(json.dumps(frozen.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
