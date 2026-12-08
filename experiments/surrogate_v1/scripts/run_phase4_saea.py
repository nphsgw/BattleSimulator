"""Phase 4: Run SAEA comparison (#1-#9) and confirmatory hypothesis tests (H1/H1b/H3/H4)."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch

from experiments.surrogate_v1.config import FrozenExperimentConfig
from experiments.surrogate_v1.metrics import (
    holm_adjust,
    wilcoxon_signed_rank_two_sided,
)
from experiments.surrogate_v1.placement_grid import default_placement_grid
from experiments.surrogate_v1.saea import (
    ALL_SAEA_METHODS,
    EvaluationCache,
    SAEAMethod,
    run_single_saea,
)
from experiments.surrogate_v1.seeds import default_seed_plan
from experiments.surrogate_v1.terrains import TerrainFamily

_ROOT = Path(__file__).resolve().parents[3]


def _summarize_confirmatory_tests(
    records: list[dict[str, Any]],
    cfg: FrozenExperimentConfig,
) -> dict[str, Any]:
    """Compute paired Wilcoxon + Holm + A12 + H3 IUT across completed runs (§9)."""
    grouped: dict[tuple[str, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    for rec in records:
        grouped[(rec["terrain_family"], rec["method"])][int(rec["run_index"])] = rec

    raw_tests: list[dict[str, Any]] = []
    terrains = sorted({rec["terrain_family"] for rec in records})
    ood_set = set(cfg.terrain_families_ood)

    for terrain in terrains:
        # H1: #7 vs #5 on HV (higher better)
        if (terrain, "learned_value_map") in grouped and (
            terrain,
            "direct_spatial_cnn",
        ) in grouped:
            common = sorted(
                set(grouped[(terrain, "learned_value_map")])
                & set(grouped[(terrain, "direct_spatial_cnn")])
            )
            if common:
                x7 = [
                    grouped[(terrain, "learned_value_map")][r]["holdout_hypervolume"]
                    for r in common
                ]
                x5 = [
                    grouped[(terrain, "direct_spatial_cnn")][r]["holdout_hypervolume"]
                    for r in common
                ]
                res = wilcoxon_signed_rank_two_sided(x7, x5)
                raw_tests.append(
                    {
                        "hypothesis": "H4_hv" if terrain in ood_set else "H1",
                        "terrain": terrain,
                        "comparison": "learned_value_map > direct_spatial_cnn (HV)",
                        "n_pairs": res.n_pairs,
                        "p_raw": res.p_value,
                        "a12": res.a12,
                        "median_diff": res.median_diff,
                        "expected_direction_met": res.median_diff > 0,
                    }
                )
                # H4 regret on OOD (lower better -> test x5 - x7 > 0)
                if terrain in ood_set:
                    r7 = [
                        grouped[(terrain, "learned_value_map")][r][
                            "holdout_pareto_regret"
                        ]
                        for r in common
                    ]
                    r5 = [
                        grouped[(terrain, "direct_spatial_cnn")][r][
                            "holdout_pareto_regret"
                        ]
                        for r in common
                    ]
                    res_r = wilcoxon_signed_rank_two_sided(r5, r7)
                    raw_tests.append(
                        {
                            "hypothesis": "H4_regret",
                            "terrain": terrain,
                            "comparison": "learned_value_map < direct_spatial_cnn (regret)",
                            "n_pairs": res_r.n_pairs,
                            "p_raw": res_r.p_value,
                            "a12": res_r.a12,
                            "median_diff": res_r.median_diff,
                            "expected_direction_met": res_r.median_diff > 0,
                        }
                    )
                # H3 IUT: (i) IGD+ non-inferiority (igd7 - igd5 < delta -> (igd5 + delta) - igd7 > 0)
                #         (ii) diversity superiority (div7 > div5)
                igd7 = [
                    grouped[(terrain, "learned_value_map")][r]["holdout_igd_plus"]
                    for r in common
                ]
                igd5 = [
                    grouped[(terrain, "direct_spatial_cnn")][r]["holdout_igd_plus"]
                    for r in common
                ]
                igd5_plus = [v + cfg.h3_noninferiority_delta for v in igd5]
                res_ni = wilcoxon_signed_rank_two_sided(igd5_plus, igd7)
                div7 = [
                    grouped[(terrain, "learned_value_map")][r]["holdout_diversity"]
                    for r in common
                ]
                div5 = [
                    grouped[(terrain, "direct_spatial_cnn")][r]["holdout_diversity"]
                    for r in common
                ]
                res_div = wilcoxon_signed_rank_two_sided(div7, div5)
                iut_p = max(res_ni.p_value, res_div.p_value)
                raw_tests.append(
                    {
                        "hypothesis": "H3_IUT",
                        "terrain": terrain,
                        "comparison": "IGD+ non-inferior AND diversity superior",
                        "n_pairs": len(common),
                        "p_raw": iut_p,
                        "p_noninferiority": res_ni.p_value,
                        "p_diversity": res_div.p_value,
                        "a12_diversity": res_div.a12,
                        "expected_direction_met": (res_ni.median_diff > 0)
                        and (res_div.median_diff > 0),
                    }
                )

        # H1b: #7 vs #6 on HV (claim gate, §7 & §13)
        if (terrain, "learned_value_map") in grouped and (
            terrain,
            "analytical_value_map",
        ) in grouped:
            common = sorted(
                set(grouped[(terrain, "learned_value_map")])
                & set(grouped[(terrain, "analytical_value_map")])
            )
            if common:
                x7 = [
                    grouped[(terrain, "learned_value_map")][r]["holdout_hypervolume"]
                    for r in common
                ]
                x6 = [
                    grouped[(terrain, "analytical_value_map")][r]["holdout_hypervolume"]
                    for r in common
                ]
                res = wilcoxon_signed_rank_two_sided(x7, x6)
                raw_tests.append(
                    {
                        "hypothesis": "H1b_claim_gate",
                        "terrain": terrain,
                        "comparison": "learned_value_map > analytical_value_map (HV)",
                        "n_pairs": res.n_pairs,
                        "p_raw": res.p_value,
                        "a12": res.a12,
                        "median_diff": res.median_diff,
                        "expected_direction_met": res.median_diff > 0,
                    }
                )

    adjusted = holm_adjust([t["p_raw"] for t in raw_tests])
    for test, p_adj in zip(raw_tests, adjusted, strict=True):
        test["p_holm"] = p_adj
        test["adopted"] = bool(
            p_adj < cfg.primary.alpha and test["expected_direction_met"]
        )

    # Per-(terrain, method) descriptive stats
    descriptive: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for (terrain, method), run_map in sorted(grouped.items()):
        vals = list(run_map.values())
        descriptive[terrain][method] = {
            "runs": float(len(vals)),
            "hv_mean": float(np.mean([v["holdout_hypervolume"] for v in vals])),
            "hv_std": float(np.std([v["holdout_hypervolume"] for v in vals])),
            "igd_mean": float(np.mean([v["holdout_igd_plus"] for v in vals])),
            "regret_mean": float(np.mean([v["holdout_pareto_regret"] for v in vals])),
            "diversity_mean": float(np.mean([v["holdout_diversity"] for v in vals])),
        }

    return {
        "alpha": cfg.primary.alpha,
        "holm_family_size": len(raw_tests),
        "confirmatory_tests": raw_tests,
        "descriptive": dict(descriptive),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 SAEA experiment.")
    parser.add_argument(
        "--config",
        type=Path,
        default=_ROOT / "experiments" / "surrogate_v1" / "frozen_config.json",
    )
    parser.add_argument(
        "--ref-fronts-dir",
        type=Path,
        default=_ROOT / "artifacts" / "surrogate_v1" / "reference_fronts_v1",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_ROOT / "artifacts" / "surrogate_v1" / "phase4_saea_v1",
    )
    parser.add_argument("--runs", type=int, default=36)
    parser.add_argument(
        "--terrains",
        nargs="+",
        default=None,
        help="Subset of terrain families (default: test + OOD or all 6).",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(ALL_SAEA_METHODS),
    )
    parser.add_argument(
        "--infill",
        choices=("uncertainty_aware", "prediction_only"),
        default="uncertainty_aware",
    )
    parser.add_argument(
        "--budget",
        choices=("candidate_heavy", "seed_heavy"),
        default="candidate_heavy",
    )
    parser.add_argument("--max-workers", type=int, default=10)
    parser.add_argument("--nn-epochs", type=int, default=25)
    parser.add_argument("--candidates-override", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = FrozenExperimentConfig.load(args.config)
    grid = default_placement_grid(cfg.bounds)
    seed_plan = default_seed_plan(
        num_runs=max(cfg.primary.runs_per_condition, args.runs)
    )
    budget = (
        cfg.primary.budget_allocation
        if args.budget == "candidate_heavy"
        else cfg.primary.sensitivity_budget_allocation
    )
    if args.candidates_override is not None:
        budget = budget.model_copy(
            update={
                "candidates_per_run": args.candidates_override,
                "initial_doe_candidates": min(
                    budget.initial_doe_candidates, args.candidates_override // 3
                ),
            }
        )

    terrains: list[TerrainFamily] = (
        [cast(TerrainFamily, t) for t in args.terrains]
        if args.terrains is not None
        else [
            cast(TerrainFamily, t)
            for t in (*cfg.terrain_families_confirmatory, *cfg.terrain_families_ood)
        ]
    )
    methods = [cast(SAEAMethod, m) for m in args.methods]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs_jsonl = args.output_dir / "runs.jsonl"
    completed_records: list[dict[str, Any]] = []
    completed_keys: set[tuple[str, str, int]] = set()
    if not args.no_resume and runs_jsonl.exists():
        for line in runs_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                completed_records.append(rec)
                completed_keys.add(
                    (rec["terrain_family"], rec["method"], int(rec["run_index"]))
                )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_cache = EvaluationCache(cfg, grid)
    print(
        f"Phase 4 SAEA on {device} | terrains={terrains} | methods={len(methods)} | "
        f"runs={args.runs} | budget={budget.candidates_per_run}x{budget.combat_seeds_per_candidate}"
    )

    for family in terrains:
        ref_path = args.ref_fronts_dir / f"{family}_s0.json"
        ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
        ref_front = np.array(ref_data["front_points"], dtype=np.float64)
        ref_hv = float(ref_data["hypervolume"])

        for run_idx in range(args.runs):
            run_seed = seed_plan.optimization_run_seeds[run_idx]
            for method in methods:
                if (family, method, run_idx) in completed_keys:
                    continue
                res = run_single_saea(
                    method=method,
                    terrain_family=family,
                    terrain_seed=0,
                    run_index=run_idx,
                    run_seed=run_seed,
                    cfg=cfg,
                    budget=budget,
                    infill_rule=cast(
                        Literal["uncertainty_aware", "prediction_only"], args.infill
                    ),
                    train_combat_seeds=seed_plan.train_combat_seeds,
                    holdout_combat_seeds=seed_plan.holdout_combat_seeds,
                    reference_front=ref_front,
                    reference_hv=ref_hv,
                    eval_cache=eval_cache,
                    max_workers=args.max_workers,
                    nn_epochs=args.nn_epochs,
                    device=device,
                )
                rec = res.to_dict()
                with runs_jsonl.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(rec, sort_keys=True) + "\n")
                completed_records.append(rec)
                completed_keys.add((family, method, run_idx))
                print(
                    f"[{family} r={run_idx:02d}] {method:24s} | "
                    f"HV={res.holdout_hypervolume:7.2f} gap={res.holdout_hv_gap:6.2f} "
                    f"IGD+={res.holdout_igd_plus:.4f} reg={res.holdout_pareto_regret:.4f} "
                    f"div={res.holdout_diversity:.3f} ({res.total_seconds:.1f}s)"
                )

    stats = _summarize_confirmatory_tests(completed_records, cfg)
    stats_path = args.output_dir / "statistical_summary.json"
    stats_path.write_text(
        json.dumps(
            {
                "phase": "phase4_saea",
                "rules_version": cfg.rules_version,
                "dataset_schema_version": cfg.dataset_schema_version,
                "infill_rule": args.infill,
                "budget": budget.model_dump(mode="json"),
                "runs_requested": args.runs,
                "total_records": len(completed_records),
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
                **stats,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nPhase 4 complete in {time.perf_counter() - t0:.2f}s -> {stats_path}")


if __name__ == "__main__":
    main()
