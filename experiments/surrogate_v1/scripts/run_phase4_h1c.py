"""Phase 4 (H1c): Warm-start SAEA comparing #7 vs #5 across offline training sizes N={100,400,1600}."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray

from experiments.surrogate_v1.config import FrozenExperimentConfig
from experiments.surrogate_v1.metrics import (
    holm_adjust,
    wilcoxon_signed_rank_two_sided,
)
from experiments.surrogate_v1.models_torch import (
    DeepEnsembleSurrogate,
    ModelKind,
    train_deep_ensemble,
)
from experiments.surrogate_v1.placement_grid import default_placement_grid
from experiments.surrogate_v1.saea import (
    EvaluationCache,
    SAEAMethod,
    run_single_saea,
)
from experiments.surrogate_v1.scripts.run_phase3_offline_eval import (
    _load_partition_tensors,
)
from experiments.surrogate_v1.seeds import default_seed_plan
from experiments.surrogate_v1.terrains import TerrainFamily, TerrainInstance

_ROOT = Path(__file__).resolve().parents[3]
_H1C_METHODS: tuple[ModelKind, ...] = (
    "direct_spatial_cnn",
    "analytical_value_map",
    "learned_value_map",
)


def _summarize_h1c(
    records: list[dict[str, Any]],
    cfg: FrozenExperimentConfig,
    random_search_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute per-N paired Wilcoxon (#7 vs #5, #7 vs #6, vs #1 random) and H1c shrinkage."""
    grouped: dict[tuple[str, int, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    for rec in records:
        grouped[(rec["terrain_family"], int(rec["n_per_terrain"]), rec["method"])][
            int(rec["run_index"])
        ] = rec

    random_grouped: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for rec in random_search_records or []:
        if rec.get("method") == "random_search":
            random_grouped[rec["terrain_family"]][int(rec["run_index"])] = rec

    terrains = sorted({rec["terrain_family"] for rec in records})
    n_sizes = sorted({int(rec["n_per_terrain"]) for rec in records})

    per_size_tests: list[dict[str, Any]] = []
    h1b_warmstart_tests: list[dict[str, Any]] = []
    vs_random_tests: list[dict[str, Any]] = []
    shrinkage_tests: list[dict[str, Any]] = []

    for terrain in terrains:
        diffs_by_n: dict[int, dict[int, float]] = {}
        for n_val in n_sizes:
            g7 = grouped.get((terrain, n_val, "learned_value_map"), {})
            g5 = grouped.get((terrain, n_val, "direct_spatial_cnn"), {})
            g6 = grouped.get((terrain, n_val, "analytical_value_map"), {})
            common = sorted(set(g7) & set(g5))
            if common:
                x7 = [float(g7[r]["holdout_hypervolume"]) for r in common]
                x5 = [float(g5[r]["holdout_hypervolume"]) for r in common]
                res = wilcoxon_signed_rank_two_sided(x7, x5)
                diffs_by_n[n_val] = {
                    r: float(g7[r]["holdout_hypervolume"])
                    - float(g5[r]["holdout_hypervolume"])
                    for r in common
                }
                per_size_tests.append(
                    {
                        "terrain": terrain,
                        "n_per_terrain": n_val,
                        "comparison": "learned_value_map > direct_spatial_cnn (HV)",
                        "n_pairs": res.n_pairs,
                        "p_raw": res.p_value,
                        "a12": res.a12,
                        "median_diff": res.median_diff,
                        "mean_diff": float(np.mean(np.array(x7) - np.array(x5))),
                        "hv_mean_5": float(np.mean(x5)),
                        "hv_mean_7": float(np.mean(x7)),
                        "expected_direction_met": res.median_diff > 0,
                    }
                )

            common_67 = sorted(set(g7) & set(g6))
            if common_67:
                x7 = [float(g7[r]["holdout_hypervolume"]) for r in common_67]
                x6 = [float(g6[r]["holdout_hypervolume"]) for r in common_67]
                res67 = wilcoxon_signed_rank_two_sided(x7, x6)
                h1b_warmstart_tests.append(
                    {
                        "hypothesis": "H1b_warmstart_claim_gate",
                        "terrain": terrain,
                        "n_per_terrain": n_val,
                        "comparison": "learned_value_map > analytical_value_map (HV)",
                        "n_pairs": res67.n_pairs,
                        "p_raw": res67.p_value,
                        "a12": res67.a12,
                        "median_diff": res67.median_diff,
                        "mean_diff": float(np.mean(np.array(x7) - np.array(x6))),
                        "hv_mean_6": float(np.mean(x6)),
                        "hv_mean_7": float(np.mean(x7)),
                        "expected_direction_met": res67.median_diff > 0,
                    }
                )

            g_rand = random_grouped.get(terrain, {})
            if g_rand:
                for m_name in _H1C_METHODS:
                    gm = grouped.get((terrain, n_val, m_name), {})
                    common_r = sorted(set(gm) & set(g_rand))
                    if not common_r:
                        continue
                    xm = [float(gm[r]["holdout_hypervolume"]) for r in common_r]
                    xr = [float(g_rand[r]["holdout_hypervolume"]) for r in common_r]
                    res_r = wilcoxon_signed_rank_two_sided(xm, xr)
                    vs_random_tests.append(
                        {
                            "terrain": terrain,
                            "n_per_terrain": n_val,
                            "method": m_name,
                            "comparison": f"{m_name} > random_search (HV)",
                            "n_pairs": res_r.n_pairs,
                            "p_raw": res_r.p_value,
                            "a12": res_r.a12,
                            "median_diff": res_r.median_diff,
                            "mean_diff": float(np.mean(np.array(xm) - np.array(xr))),
                            "hv_mean_method": float(np.mean(xm)),
                            "hv_mean_random": float(np.mean(xr)),
                            "expected_direction_met": res_r.median_diff > 0,
                        }
                    )

        if len(n_sizes) >= 2:
            n_lo, n_hi = n_sizes[0], n_sizes[-1]
            d_lo = diffs_by_n.get(n_lo, {})
            d_hi = diffs_by_n.get(n_hi, {})
            common = sorted(set(d_lo) & set(d_hi))
            if common:
                v_lo = [d_lo[r] for r in common]
                v_hi = [d_hi[r] for r in common]
                # H1c predicts (#7 - #5) advantage is larger at N_lo than at N_hi.
                res_s = wilcoxon_signed_rank_two_sided(v_lo, v_hi)
                shrinkage_tests.append(
                    {
                        "hypothesis": "H1c_shrinkage",
                        "terrain": terrain,
                        "n_low": n_lo,
                        "n_high": n_hi,
                        "comparison": f"(HV_7 - HV_5)@N={n_lo} > (HV_7 - HV_5)@N={n_hi}",
                        "n_pairs": res_s.n_pairs,
                        "p_raw": res_s.p_value,
                        "a12": res_s.a12,
                        "median_diff_lo": float(np.median(v_lo)),
                        "median_diff_hi": float(np.median(v_hi)),
                        "median_shrinkage": res_s.median_diff,
                        "expected_direction_met": res_s.median_diff > 0,
                    }
                )

    for family_tests in (
        per_size_tests,
        h1b_warmstart_tests,
        vs_random_tests,
        shrinkage_tests,
    ):
        if family_tests:
            for test, p_adj in zip(
                family_tests,
                holm_adjust([t["p_raw"] for t in family_tests]),
                strict=True,
            ):
                test["p_holm"] = p_adj
                test["adopted"] = bool(
                    p_adj < cfg.primary.alpha and test["expected_direction_met"]
                )

    descriptive: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for (terrain, n_val, method), run_map in sorted(grouped.items()):
        vals = list(run_map.values())
        descriptive[f"{terrain}_N{n_val}"][method] = {
            "runs": float(len(vals)),
            "hv_mean": float(np.mean([v["holdout_hypervolume"] for v in vals])),
            "hv_std": float(np.std([v["holdout_hypervolume"] for v in vals])),
            "igd_mean": float(np.mean([v["holdout_igd_plus"] for v in vals])),
            "regret_mean": float(np.mean([v["holdout_pareto_regret"] for v in vals])),
            "diversity_mean": float(np.mean([v["holdout_diversity"] for v in vals])),
        }

    return {
        "alpha": cfg.primary.alpha,
        "per_size_tests": per_size_tests,
        "h1b_warmstart_tests": h1b_warmstart_tests,
        "vs_random_tests": vs_random_tests,
        "shrinkage_tests": shrinkage_tests,
        "descriptive": dict(descriptive),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Phase 4 H1c warm-start SAEA (#5 vs #7 across offline N)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_ROOT / "experiments" / "surrogate_v1" / "frozen_config.json",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=_ROOT / "artifacts" / "surrogate_v1" / "offline_surrogate_v1",
    )
    parser.add_argument(
        "--ref-fronts-dir",
        type=Path,
        default=_ROOT / "artifacts" / "surrogate_v1" / "reference_fronts_v1",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_ROOT / "artifacts" / "surrogate_v1" / "phase4_h1c_v1",
    )
    parser.add_argument(
        "--primary-runs-jsonl",
        type=Path,
        default=_ROOT / "artifacts" / "surrogate_v1" / "phase4_saea_v1" / "runs.jsonl",
        help="Optional Primary runs.jsonl to extract paired random_search baseline.",
    )
    parser.add_argument("--runs", type=int, default=36)
    parser.add_argument(
        "--terrains",
        nargs="+",
        default=["valley_scattered_cover", "chokepoint_ood"],
    )
    parser.add_argument("--pretrain-epochs", type=int, default=40)
    parser.add_argument("--finetune-epochs", type=int, default=15)
    parser.add_argument("--finetune-lr", type=float, default=3e-4)
    parser.add_argument("--pretrain-seed", type=int, default=2026)
    parser.add_argument("--max-workers", type=int, default=10)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = FrozenExperimentConfig.load(args.config)
    grid = default_placement_grid(cfg.bounds)
    seed_plan = default_seed_plan(
        num_runs=max(cfg.primary.runs_per_condition, args.runs)
    )
    budget = cfg.primary.budget_allocation
    terrains = [cast(TerrainFamily, t) for t in args.terrains]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs_jsonl = args.output_dir / "runs.jsonl"
    completed_records: list[dict[str, Any]] = []
    completed_keys: set[tuple[str, int, str, int]] = set()
    if not args.no_resume and runs_jsonl.exists():
        for line in runs_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                completed_records.append(rec)
                completed_keys.add(
                    (
                        rec["terrain_family"],
                        int(rec["n_per_terrain"]),
                        rec["method"],
                        int(rec["run_index"]),
                    )
                )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Phase 4 H1c warm-start SAEA on {device} | terrains={terrains} | "
        f"N={list(cfg.h1c_training_sizes)} | runs={args.runs} | "
        f"budget={budget.candidates_per_run}x{budget.combat_seeds_per_candidate}"
    )

    summary_df = pd.read_parquet(args.dataset_dir / "candidate_summary.parquet")
    train_full_df = summary_df[summary_df["partition"] == "train"].reset_index(
        drop=True
    )
    terrain_cache: dict[
        tuple[str, int],
        tuple[TerrainInstance, NDArray[np.float32], NDArray[np.float32]],
    ] = {}

    pretrained_map: dict[tuple[int, ModelKind], DeepEnsembleSurrogate] = {}
    for n_per_terrain in cfg.h1c_training_sizes:
        needed_kinds = [
            kind
            for kind in _H1C_METHODS
            if any(
                (family, n_per_terrain, kind, run_idx) not in completed_keys
                for family in terrains
                for run_idx in range(args.runs)
            )
        ]
        if not needed_kinds:
            continue
        sub_train = train_full_df[
            train_full_df["candidate_index"] < n_per_terrain
        ].reset_index(drop=True)
        tr_raw, tr_pl, tr_ana, tr_agg, tr_y = _load_partition_tensors(
            sub_train, grid, cfg.objectives, terrain_cache
        )
        for kind in needed_kinds:
            t_p = time.perf_counter()
            ens = train_deep_ensemble(
                kind,
                raw_terrain=tr_raw,
                placement_grid=tr_pl,
                analytical_vmap=tr_ana,
                agg_features=tr_agg,
                targets=tr_y,
                ensemble_size=cfg.primary.ensemble_size,
                k_channels=cfg.primary.bottleneck_channels_k,
                epochs=args.pretrain_epochs,
                batch_size=64,
                lr=1e-3,
                weight_decay=1e-4,
                tv_weight=1e-3,
                seed=args.pretrain_seed,
                device=device,
            )
            pretrained_map[(n_per_terrain, kind)] = ens
            print(
                f"Pretrained {kind:20s} N={n_per_terrain:4d}/terrain "
                f"(total={len(sub_train)}) in {time.perf_counter() - t_p:.2f}s"
            )

    eval_cache = EvaluationCache(cfg, grid)

    for family in terrains:
        ref_path = args.ref_fronts_dir / f"{family}_s0.json"
        ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
        ref_front = np.array(ref_data["front_points"], dtype=np.float64)
        ref_hv = float(ref_data["hypervolume"])

        for n_per_terrain in cfg.h1c_training_sizes:
            for run_idx in range(args.runs):
                run_seed = seed_plan.optimization_run_seeds[run_idx]
                for kind in _H1C_METHODS:
                    if (family, n_per_terrain, kind, run_idx) in completed_keys:
                        continue
                    res = run_single_saea(
                        method=cast(SAEAMethod, kind),
                        terrain_family=family,
                        terrain_seed=0,
                        run_index=run_idx,
                        run_seed=run_seed,
                        cfg=cfg,
                        budget=budget,
                        infill_rule=cast(
                            Literal["uncertainty_aware", "prediction_only"],
                            cfg.primary.infill_rule,
                        ),
                        train_combat_seeds=seed_plan.train_combat_seeds,
                        holdout_combat_seeds=seed_plan.holdout_combat_seeds,
                        reference_front=ref_front,
                        reference_hv=ref_hv,
                        eval_cache=eval_cache,
                        max_workers=args.max_workers,
                        nn_epochs=args.finetune_epochs,
                        device=device,
                        pretrained_ensemble=pretrained_map[(n_per_terrain, kind)],
                        finetune_lr=args.finetune_lr,
                    )
                    rec = res.to_dict()
                    rec["n_per_terrain"] = n_per_terrain
                    rec["pretrain_epochs"] = args.pretrain_epochs
                    rec["finetune_epochs"] = args.finetune_epochs
                    rec["finetune_lr"] = args.finetune_lr
                    with runs_jsonl.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(rec, sort_keys=True) + "\n")
                    completed_records.append(rec)
                    completed_keys.add((family, n_per_terrain, kind, run_idx))
                    print(
                        f"[{family} N={n_per_terrain:4d} r={run_idx:02d}] {kind:20s} | "
                        f"HV={res.holdout_hypervolume:7.2f} gap={res.holdout_hv_gap:6.2f} "
                        f"IGD+={res.holdout_igd_plus:.4f} reg={res.holdout_pareto_regret:.4f} "
                        f"div={res.holdout_diversity:.3f} ({res.total_seconds:.1f}s)"
                    )

    random_records: list[dict[str, Any]] = []
    if args.primary_runs_jsonl.exists():
        for line in args.primary_runs_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("method") == "random_search":
                    random_records.append(rec)

    stats = _summarize_h1c(completed_records, cfg, random_search_records=random_records)
    stats_path = args.output_dir / "h1c_summary.json"
    stats_path.write_text(
        json.dumps(
            {
                "phase": "phase4_h1c_warmstart",
                "rules_version": cfg.rules_version,
                "dataset_schema_version": cfg.dataset_schema_version,
                "infill_rule": cfg.primary.infill_rule,
                "budget": budget.model_dump(mode="json"),
                "pretrain_epochs": args.pretrain_epochs,
                "finetune_epochs": args.finetune_epochs,
                "finetune_lr": args.finetune_lr,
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
    print(f"\nPhase 4 H1c complete in {time.perf_counter() - t0:.2f}s -> {stats_path}")


if __name__ == "__main__":
    main()
