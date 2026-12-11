"""Phase 4: Run v2 SAEA comparison (#1-#9) and confirmatory hypothesis tests."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch

from experiments.surrogate_v1.metrics import (
    holm_adjust,
    wilcoxon_signed_rank_two_sided,
)
from experiments.surrogate_v1.seeds import default_seed_plan
from experiments.surrogate_v1.terrains import TerrainFamily
from experiments.surrogate_v2.config import FrozenExperimentConfigV2
from experiments.surrogate_v2.saea import (
    ALL_SAEA_METHODS,
    EvaluationCacheV2,
    SAEAMethod,
    run_single_saea_v2,
)


def _summarize_confirmatory_tests_v2(
    records: list[dict[str, Any]],
    cfg: FrozenExperimentConfigV2,
) -> dict[str, Any]:
    grouped: dict[tuple[str, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    for rec in records:
        grouped[(rec["terrain_family"], rec["method"])][int(rec["run_index"])] = rec

    raw_tests: list[dict[str, Any]] = []
    terrains = sorted({rec["terrain_family"] for rec in records})
    ood_set = set(cfg.terrain_families_ood)

    for terrain in terrains:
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

    adjusted = holm_adjust([t["p_raw"] for t in raw_tests]) if raw_tests else ()
    for test, p_adj in zip(raw_tests, adjusted, strict=True):
        test["p_holm"] = p_adj
        test["adopted"] = bool(
            p_adj < cfg.primary.alpha and test["expected_direction_met"]
        )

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


def run_phase4_v2(
    *,
    frozen_path: Path = Path("experiments/surrogate_v2/frozen_config.json"),
    ref_fronts_path: Path = Path(
        "artifacts/surrogate_v2/phase2_reference_fronts_v2/reference_fronts.json"
    ),
    output_dir: Path = Path("artifacts/surrogate_v2/phase4_saea_v2"),
    num_runs: int = 36,
    methods: tuple[SAEAMethod, ...] = ALL_SAEA_METHODS,
    terrains: tuple[TerrainFamily, ...] | None = None,
    infill_rule: Literal["uncertainty_aware", "prediction_only"] = "uncertainty_aware",
    budget_mode: Literal["candidate_heavy", "seed_heavy"] = "candidate_heavy",
    nn_epochs: int = 25,
    max_workers: int = 10,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = FrozenExperimentConfigV2.load(frozen_path)
    ref_data = json.loads(ref_fronts_path.read_text(encoding="utf-8"))
    seed_plan = default_seed_plan(
        num_runs=max(num_runs, cfg.primary.runs_per_condition)
    )
    holdout_n = tuple(int(s) for s in ref_data["holdout_seeds_north"])
    holdout_s = tuple(int(s) for s in ref_data["holdout_seeds_south"])
    budget = (
        cfg.primary.budget_allocation
        if budget_mode == "candidate_heavy"
        else cfg.primary.sensitivity_budget_allocation
    )
    selected_terrains: tuple[TerrainFamily, ...] = (
        (
            *cast(tuple[TerrainFamily, ...], cfg.terrain_families_confirmatory),
            *cast(tuple[TerrainFamily, ...], cfg.terrain_families_ood),
        )
        if terrains is None
        else terrains
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "runs.jsonl"
    completed_keys: set[tuple[str, str, int]] = set()
    records: list[dict[str, Any]] = []
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            key = (
                str(rec["terrain_family"]),
                str(rec["method"]),
                int(rec["run_index"]),
            )
            if key not in completed_keys:
                completed_keys.add(key)
                records.append(rec)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_planned = len(selected_terrains) * len(methods) * num_runs
    print(
        f"Phase 4 v2: {total_planned} planned runs "
        f"({len(completed_keys)} resumed) | device={device} | workers={max_workers} | "
        f"budget={budget.name} ({budget.candidates_per_run}x{budget.combat_seeds_per_candidate})"
    )

    with EvaluationCacheV2(cfg, max_workers=max_workers) as eval_cache:
        with jsonl_path.open("a", encoding="utf-8") as fh:
            for family in selected_terrains:
                front_info = ref_data["fronts"][family]
                ref_front = np.asarray(front_info["reference_points"], dtype=np.float64)
                ref_hv = float(front_info["reference_hypervolume"])
                for run_idx in range(num_runs):
                    run_seed = int(seed_plan.optimization_run_seeds[run_idx])
                    for method in methods:
                        key = (family, method, run_idx)
                        if key in completed_keys:
                            continue
                        res = run_single_saea_v2(
                            method=method,
                            terrain_family=family,
                            terrain_seed=0,
                            run_index=run_idx,
                            run_seed=run_seed,
                            cfg=cfg,
                            budget=budget,
                            infill_rule=infill_rule,
                            train_combat_seeds=seed_plan.train_combat_seeds,
                            holdout_seeds_north=holdout_n,
                            holdout_seeds_south=holdout_s,
                            reference_front=ref_front,
                            reference_hv=ref_hv,
                            eval_cache=eval_cache,
                            nn_epochs=nn_epochs,
                            device=device,
                        )
                        rec = res.to_dict()
                        fh.write(json.dumps(rec, sort_keys=True) + "\n")
                        fh.flush()
                        completed_keys.add(key)
                        records.append(rec)
                    if (run_idx + 1) % 6 == 0 or (run_idx + 1) == num_runs:
                        elapsed = time.perf_counter() - t0
                        print(
                            f"  [{family:24s}] run {run_idx + 1:2d}/{num_runs} done "
                            f"({len(completed_keys)}/{total_planned}, elapsed={elapsed / 60:.1f}m)",
                            flush=True,
                        )

    summary = _summarize_confirmatory_tests_v2(records, cfg)
    summary["elapsed_seconds"] = time.perf_counter() - t0
    summary["completed_runs"] = len(records)
    summary_path = output_dir / "statistical_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"Phase 4 v2 summary saved ({summary['elapsed_seconds'] / 60:.1f}m) -> {summary_path}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run surrogate v2 Phase 4 SAEA benchmark."
    )
    parser.add_argument("--runs", type=int, default=36)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--nn-epochs", type=int, default=25)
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
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/surrogate_v2/phase4_saea_v2"),
    )
    parser.add_argument("--terrains", nargs="*", default=None)
    args = parser.parse_args()
    terrains = None if args.terrains is None else tuple(args.terrains)
    run_phase4_v2(
        output_dir=args.output_dir,
        num_runs=args.runs,
        terrains=cast(tuple[TerrainFamily, ...] | None, terrains),
        infill_rule=args.infill,
        budget_mode=args.budget,
        nn_epochs=args.nn_epochs,
        max_workers=args.workers,
    )


if __name__ == "__main__":
    main()
