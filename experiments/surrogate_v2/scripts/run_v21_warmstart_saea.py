"""v2.1 Warm-Start SAEA benchmark on 3 completely unseen terrain families."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch

from experiments.surrogate_v1.analytical_value_map import (
    compute_analytical_value_map,
    encode_raw_terrain,
)
from experiments.surrogate_v1.metrics import (
    additive_epsilon_indicator,
    holm_adjust,
    hypervolume_2d,
    igd_plus,
    objective_diversity_spread,
    pareto_front_indices,
    pareto_regret,
    uniform_2d_weights,
    wilcoxon_signed_rank_two_sided,
)
from experiments.surrogate_v1.seeds import default_seed_plan
from experiments.surrogate_v1.terrains import TerrainFamily, generate_terrain_instance
from experiments.surrogate_v2.config import FrozenExperimentConfigV2
from experiments.surrogate_v2.features import build_batch_tensors_v2
from experiments.surrogate_v2.models_torch import (
    DeepEnsembleSurrogateV2,
    ModelKind,
    build_model_v2,
    finetune_deep_ensemble_v2,
    train_deep_ensemble_v2,
)
from experiments.surrogate_v2.nsga2 import generate_offspring_v2, nsga2_select
from experiments.surrogate_v2.placement_grid import (
    Team0Placement,
    default_placement_grid_v2,
    sample_feasible_team0_placements,
    select_dual_enemy_formations,
)
from experiments.surrogate_v2.saea import EvaluationCacheV2
from experiments.surrogate_v2.terrains_v21 import V21_EVAL_FAMILIES

V21Method = Literal[
    "random_search",
    "aggregate_mlp_scratch",
    "aggregate_mlp_warm",
    "direct_spatial_cnn_warm",
    "analytical_value_map_warm",
    "learned_value_map_warm",
]

ALL_V21_METHODS: tuple[V21Method, ...] = (
    "random_search",
    "aggregate_mlp_scratch",
    "aggregate_mlp_warm",
    "direct_spatial_cnn_warm",
    "analytical_value_map_warm",
    "learned_value_map_warm",
)


def _load_ckpt(
    ckpt_path: Path, cfg: FrozenExperimentConfigV2, device: torch.device
) -> DeepEnsembleSurrogateV2:
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    kind = cast(ModelKind, payload["kind"])
    agg_mean = np.asarray(payload["agg_mean"], dtype=np.float32)
    y_mean = np.asarray(payload["y_mean"], dtype=np.float32)
    models = []
    for sd in payload["state_dicts"]:
        model = build_model_v2(
            kind,
            agg_in_dim=int(agg_mean.shape[0]),
            k_channels=cfg.primary.bottleneck_channels_k,
            out_dim=int(y_mean.shape[0]),
        ).to(device)
        model.load_state_dict(sd)
        model.eval()
        models.append(model)
    return DeepEnsembleSurrogateV2(
        kind=kind,
        models=models,
        y_mean=y_mean,
        y_std=np.asarray(payload["y_std"], dtype=np.float32),
        agg_mean=agg_mean,
        agg_std=np.asarray(payload["agg_std"], dtype=np.float32),
        device=device,
    )


def _run_one_v21(
    *,
    method: V21Method,
    terrain_family: TerrainFamily,
    run_index: int,
    run_seed: int,
    cfg: FrozenExperimentConfigV2,
    candidates_per_run: int,
    initial_doe: int,
    batch_size: int,
    seeds_per_formation: int,
    train_combat_seeds: tuple[int, ...],
    holdout_n: tuple[int, ...],
    holdout_s: tuple[int, ...],
    reference_front: np.ndarray,
    reference_hv: float,
    eval_cache: EvaluationCacheV2,
    pretrained_map: dict[str, DeepEnsembleSurrogateV2],
    finetune_epochs: int,
    scratch_epochs: int,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    grid = default_placement_grid_v2(cfg.bounds)
    terrain = generate_terrain_instance(terrain_family, 0, bounds=cfg.bounds)
    north_t1, south_t1 = select_dual_enemy_formations(terrain, grid)
    cached_raw = encode_raw_terrain(terrain)
    cached_ana = compute_analytical_value_map(terrain)
    crn_seeds = train_combat_seeds[:seeds_per_formation]

    doe_rng = np.random.default_rng(run_seed * 7919 + 11)
    opt_rng = np.random.default_rng(run_seed * 104729 + 3)

    archive_placements = sample_feasible_team0_placements(
        grid, initial_doe, doe_rng, unique=True
    )
    seen_keys = {p.key() for p in archive_placements}
    archive_objs = eval_cache.evaluate_dual_batch(
        terrain_family, 0, archive_placements, crn_seeds, crn_seeds
    )

    remaining = candidates_per_run - len(archive_placements)
    iteration = 0
    while remaining > 0:
        iteration += 1
        batch_k = min(batch_size, remaining)
        if method == "random_search":
            next_batch: list[Team0Placement] = []
            while len(next_batch) < batch_k:
                for c in sample_feasible_team0_placements(
                    grid, batch_k * 2, opt_rng, unique=True
                ):
                    if c.key() not in seen_keys:
                        seen_keys.add(c.key())
                        next_batch.append(c)
                        if len(next_batch) == batch_k:
                            break
        else:
            pop_idx = nsga2_select(archive_objs, min(len(archive_placements), 40))
            pop_p = [archive_placements[i] for i in pop_idx]
            pop_o = archive_objs[pop_idx]
            evo_pool = generate_offspring_v2(
                pop_p, pop_o, max(batch_k * 8, 80), grid, opt_rng, seen_keys=seen_keys
            )
            pool_keys = seen_keys | {p.key() for p in evo_pool}
            rand_pool: list[Team0Placement] = []
            for c in sample_feasible_team0_placements(grid, 60, opt_rng, unique=True):
                if c.key() not in pool_keys:
                    pool_keys.add(c.key())
                    rand_pool.append(c)
                    if len(rand_pool) >= 40:
                        break
            candidate_pool = evo_pool + rand_pool

            tr_raw, tr_pl, tr_ana, tr_agg = build_batch_tensors_v2(
                terrain,
                archive_placements,
                grid,
                north_t1=north_t1,
                south_t1=south_t1,
                cached_raw=cached_raw,
                cached_analytical=cached_ana,
            )
            if method == "aggregate_mlp_scratch":
                ens = train_deep_ensemble_v2(
                    "aggregate_mlp",
                    tr_raw,
                    tr_pl,
                    tr_ana,
                    tr_agg,
                    archive_objs.astype(np.float32),
                    ensemble_size=cfg.primary.ensemble_size,
                    k_channels=cfg.primary.bottleneck_channels_k,
                    epochs=scratch_epochs,
                    batch_size=32,
                    lr=1e-3,
                    seed=run_seed * 100 + iteration,
                    device=device,
                )
            else:
                base_kind = method.removesuffix("_warm")
                ens = finetune_deep_ensemble_v2(
                    pretrained_map[base_kind],
                    tr_raw,
                    tr_pl,
                    tr_ana,
                    tr_agg,
                    archive_objs.astype(np.float32),
                    epochs=finetune_epochs,
                    batch_size=32,
                    lr=3e-4,
                    seed=run_seed * 100 + iteration,
                )
            pl_raw, pl_pl, pl_ana, pl_agg = build_batch_tensors_v2(
                terrain,
                candidate_pool,
                grid,
                north_t1=north_t1,
                south_t1=south_t1,
                cached_raw=cached_raw,
                cached_analytical=cached_ana,
            )
            pred_mean, pred_std = ens.predict(pl_raw, pl_pl, pl_ana, pl_agg)
            acq = pred_mean + 1.0 * pred_std
            chosen = nsga2_select(acq, batch_k)
            next_batch = [candidate_pool[i] for i in chosen]
            seen_keys.update(p.key() for p in next_batch)

        batch_objs = eval_cache.evaluate_dual_batch(
            terrain_family, 0, next_batch, crn_seeds, crn_seeds
        )
        archive_placements.extend(next_batch)
        archive_objs = np.vstack([archive_objs, batch_objs])
        remaining -= len(next_batch)

    nd_idx = nsga2_select(
        archive_objs, min(20, int(pareto_front_indices(archive_objs).size))
    )
    final_cands = [archive_placements[i] for i in nd_idx]
    ho_objs = eval_cache.evaluate_dual_batch(
        terrain_family, 0, final_cands, holdout_n, holdout_s
    )
    nd_ho = pareto_front_indices(ho_objs)
    nd_pts = ho_objs[nd_ho]

    hv = hypervolume_2d(nd_pts, cfg.hypervolume_reference_point)
    lo = np.asarray(cfg.regret_normalization_min, dtype=np.float64)
    hi = np.asarray(cfg.regret_normalization_max, dtype=np.float64)
    span = np.maximum(hi - lo, 1e-12)
    return {
        "method": method,
        "terrain_family": terrain_family,
        "run_index": run_index,
        "run_seed": run_seed,
        "candidates_per_run": candidates_per_run,
        "holdout_hypervolume": hv,
        "holdout_hv_gap": max(reference_hv - hv, 0.0),
        "holdout_igd_plus": igd_plus(
            (nd_pts - lo) / span, (reference_front - lo) / span
        ),
        "holdout_epsilon": additive_epsilon_indicator(
            (nd_pts - lo) / span, (reference_front - lo) / span
        ),
        "holdout_pareto_regret": pareto_regret(
            nd_pts,
            reference_front,
            norm_min=cfg.regret_normalization_min,
            norm_max=cfg.regret_normalization_max,
            weights=uniform_2d_weights(cfg.regret_weight_count),
            augmented_rho=cfg.regret_augmented_rho,
        ),
        "holdout_diversity": objective_diversity_spread(
            nd_pts,
            norm_min=cfg.regret_normalization_min,
            norm_max=cfg.regret_normalization_max,
        ),
        "total_seconds": round(time.perf_counter() - t0, 3),
    }


def _summarize_v21(
    records: list[dict[str, Any]], cfg: FrozenExperimentConfigV2
) -> dict[str, Any]:
    grouped: dict[tuple[str, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    for rec in records:
        grouped[(rec["terrain_family"], rec["method"])][int(rec["run_index"])] = rec

    terrains = sorted({rec["terrain_family"] for rec in records})
    comparisons = (
        ("H_transfer_vs_direct", "learned_value_map_warm", "direct_spatial_cnn_warm"),
        (
            "H1b_transfer_claim_gate",
            "learned_value_map_warm",
            "analytical_value_map_warm",
        ),
        ("H_transfer_vs_agg_warm", "learned_value_map_warm", "aggregate_mlp_warm"),
        ("H_transfer_vs_scratch", "learned_value_map_warm", "aggregate_mlp_scratch"),
    )
    raw_tests: list[dict[str, Any]] = []
    for terrain in terrains:
        for hyp, m_a, m_b in comparisons:
            if (terrain, m_a) in grouped and (terrain, m_b) in grouped:
                common = sorted(
                    set(grouped[(terrain, m_a)]) & set(grouped[(terrain, m_b)])
                )
                if common:
                    xa = [
                        grouped[(terrain, m_a)][r]["holdout_hypervolume"]
                        for r in common
                    ]
                    xb = [
                        grouped[(terrain, m_b)][r]["holdout_hypervolume"]
                        for r in common
                    ]
                    res = wilcoxon_signed_rank_two_sided(xa, xb)
                    raw_tests.append(
                        {
                            "hypothesis": hyp,
                            "terrain": terrain,
                            "comparison": f"{m_a} > {m_b} (HV)",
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

    desc: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for (terrain, method), rmap in sorted(grouped.items()):
        vals = list(rmap.values())
        desc[terrain][method] = {
            "runs": float(len(vals)),
            "hv_mean": float(np.mean([v["holdout_hypervolume"] for v in vals])),
            "hv_std": float(np.std([v["holdout_hypervolume"] for v in vals])),
            "igd_mean": float(np.mean([v["holdout_igd_plus"] for v in vals])),
            "regret_mean": float(np.mean([v["holdout_pareto_regret"] for v in vals])),
        }
    return {
        "alpha": cfg.primary.alpha,
        "holm_family_size": len(raw_tests),
        "confirmatory_tests": raw_tests,
        "descriptive": dict(desc),
    }


def run_v21_warmstart(
    *,
    frozen_path: Path = Path("experiments/surrogate_v2/frozen_config.json"),
    ref_fronts_path: Path = Path(
        "artifacts/surrogate_v2/phase2_reference_fronts_v2/reference_fronts.json"
    ),
    ckpt_dir: Path = Path("artifacts/surrogate_v21/checkpoints"),
    output_dir: Path = Path("artifacts/surrogate_v21/warmstart_saea_40c"),
    num_runs: int = 36,
    candidates_per_run: int = 40,
    initial_doe: int = 10,
    batch_size: int = 10,
    seeds_per_formation: int = 6,
    finetune_epochs: int = 15,
    scratch_epochs: int = 25,
    max_workers: int = 10,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = FrozenExperimentConfigV2.load(frozen_path)
    ref_data = json.loads(ref_fronts_path.read_text(encoding="utf-8"))
    seed_plan = default_seed_plan(
        num_runs=max(num_runs, cfg.primary.runs_per_condition)
    )
    ho_n = tuple(int(s) for s in ref_data["holdout_seeds_north"])
    ho_s = tuple(int(s) for s in ref_data["holdout_seeds_south"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pretrained_map = {
        kind: _load_ckpt(ckpt_dir / f"{kind}_6fam.pt", cfg, device)
        for kind in (
            "aggregate_mlp",
            "direct_spatial_cnn",
            "analytical_value_map",
            "learned_value_map",
        )
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "runs.jsonl"
    completed: set[tuple[str, str, int]] = set()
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
            if key not in completed:
                completed.add(key)
                records.append(rec)

    total = len(V21_EVAL_FAMILIES) * len(ALL_V21_METHODS) * num_runs
    print(
        f"v2.1 Warm-Start SAEA: {total} planned runs ({len(completed)} resumed) | "
        f"budget={candidates_per_run}x{seeds_per_formation * 2} | device={device} | workers={max_workers}"
    )

    with EvaluationCacheV2(cfg, max_workers=max_workers) as eval_cache:
        with jsonl_path.open("a", encoding="utf-8") as fh:
            for family in V21_EVAL_FAMILIES:
                finfo = ref_data["fronts"][family]
                ref_front = np.asarray(finfo["reference_points"], dtype=np.float64)
                ref_hv = float(finfo["reference_hypervolume"])
                for run_idx in range(num_runs):
                    run_seed = int(seed_plan.optimization_run_seeds[run_idx])
                    for method in ALL_V21_METHODS:
                        key = (family, method, run_idx)
                        if key in completed:
                            continue
                        rec = _run_one_v21(
                            method=method,
                            terrain_family=family,
                            run_index=run_idx,
                            run_seed=run_seed,
                            cfg=cfg,
                            candidates_per_run=candidates_per_run,
                            initial_doe=initial_doe,
                            batch_size=batch_size,
                            seeds_per_formation=seeds_per_formation,
                            train_combat_seeds=seed_plan.train_combat_seeds,
                            holdout_n=ho_n,
                            holdout_s=ho_s,
                            reference_front=ref_front,
                            reference_hv=ref_hv,
                            eval_cache=eval_cache,
                            pretrained_map=pretrained_map,
                            finetune_epochs=finetune_epochs,
                            scratch_epochs=scratch_epochs,
                            device=device,
                        )
                        fh.write(json.dumps(rec, sort_keys=True) + "\n")
                        fh.flush()
                        completed.add(key)
                        records.append(rec)
                    if (run_idx + 1) % 6 == 0 or (run_idx + 1) == num_runs:
                        print(
                            f"  [{family:22s}] run {run_idx + 1:2d}/{num_runs} done "
                            f"({len(completed)}/{total}, elapsed={(time.perf_counter() - t0) / 60:.1f}m)",
                            flush=True,
                        )

    summary = _summarize_v21(records, cfg)
    summary["elapsed_seconds"] = time.perf_counter() - t0
    summary["completed_runs"] = len(records)
    out_json = output_dir / "statistical_summary.json"
    out_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"v2.1 Warm-Start summary saved ({summary['elapsed_seconds'] / 60:.1f}m) -> {out_json}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v2.1 warm-start SAEA benchmark.")
    parser.add_argument("--runs", type=int, default=36)
    parser.add_argument("--candidates", type=int, default=40)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/surrogate_v21/warmstart_saea_40c"),
    )
    args = parser.parse_args()
    run_v21_warmstart(
        output_dir=args.output_dir,
        num_runs=args.runs,
        candidates_per_run=args.candidates,
        max_workers=args.workers,
    )


if __name__ == "__main__":
    main()
