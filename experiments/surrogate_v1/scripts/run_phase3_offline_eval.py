"""Phase 3: Offline evaluation of surrogate models #4-#9 and H2 analysis on GPU."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray

from experiments.surrogate_v1.analytical_value_map import (
    compute_analytical_value_map,
    encode_raw_terrain,
)
from experiments.surrogate_v1.config import FrozenExperimentConfig
from experiments.surrogate_v1.features import extract_aggregate_features
from experiments.surrogate_v1.metrics import (
    pairwise_dominance_accuracy,
    pareto_front_indices,
    spearman_rho,
)
from experiments.surrogate_v1.models_torch import (
    ALL_ML_MODELS,
    ModelKind,
    count_trainable_parameters,
    train_deep_ensemble,
    verify_parameter_budget_parity,
)
from experiments.surrogate_v1.placement_grid import (
    DiscretePlacement,
    PlacementGrid,
    default_placement_grid,
    placement_to_grid_tensor,
)
from experiments.surrogate_v1.terrains import (
    TerrainFamily,
    TerrainInstance,
    generate_terrain_instance,
)

_ROOT = Path(__file__).resolve().parents[3]


def _load_partition_tensors(
    df: pd.DataFrame,
    grid: PlacementGrid,
    objectives: tuple[str, str],
    terrain_cache: dict[
        tuple[str, int],
        tuple[TerrainInstance, NDArray[np.float32], NDArray[np.float32]],
    ],
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
]:
    n = len(df)
    raw_list: list[NDArray[np.float32]] = []
    pl_list: list[NDArray[np.float32]] = []
    ana_list: list[NDArray[np.float32]] = []
    agg_list: list[NDArray[np.float32]] = []

    for row in df.itertuples(index=False):
        key = (str(row.terrain_family), int(row.terrain_seed))
        if key not in terrain_cache:
            inst = generate_terrain_instance(
                cast(TerrainFamily, key[0]), key[1], bounds=grid.bounds
            )
            terrain_cache[key] = (
                inst,
                encode_raw_terrain(inst),
                compute_analytical_value_map(inst),
            )
        inst, raw, ana = terrain_cache[key]
        placement = DiscretePlacement(
            (int(row.a_vanguard_cell), int(row.a_marksman_cell)),
            (int(row.b_vanguard_cell), int(row.b_marksman_cell)),
        )
        raw_list.append(raw)
        ana_list.append(ana)
        pl_list.append(
            placement_to_grid_tensor(placement, grid, (raw.shape[1], raw.shape[2]))
        )
        agg_list.append(extract_aggregate_features(inst, placement, grid))

    targets = df[[objectives[0], objectives[1]]].to_numpy(dtype=np.float32)
    assert targets.shape == (n, 2)
    return (
        np.stack(raw_list, axis=0),
        np.stack(pl_list, axis=0),
        np.stack(ana_list, axis=0),
        np.stack(agg_list, axis=0),
        targets,
    )


def _evaluate_predictions(
    y_true: NDArray[np.float64],
    y_pred: NDArray[np.float64],
    y_std: NDArray[np.float64],
    *,
    norm_min: tuple[float, float],
    norm_max: tuple[float, float],
    top_k: int = 20,
) -> dict[str, float]:
    lo = np.asarray(norm_min, dtype=np.float64)
    hi = np.asarray(norm_max, dtype=np.float64)
    span = np.maximum(hi - lo, 1e-12)
    yt_n = (y_true - lo) / span
    yp_n = (y_pred - lo) / span

    rmse_0 = float(np.sqrt(np.mean((y_pred[:, 0] - y_true[:, 0]) ** 2)))
    rmse_1 = float(np.sqrt(np.mean((y_pred[:, 1] - y_true[:, 1]) ** 2)))
    mae_0 = float(np.mean(np.abs(y_pred[:, 0] - y_true[:, 0])))
    mae_1 = float(np.mean(np.abs(y_pred[:, 1] - y_true[:, 1])))
    norm_rmse = float(np.sqrt(np.mean((yp_n - yt_n) ** 2)))

    rho_0 = spearman_rho(y_true[:, 0], y_pred[:, 0])
    rho_1 = spearman_rho(y_true[:, 1], y_pred[:, 1])

    # Pairwise dominance accuracy on deterministic subsample (up to 250 pts -> ~31k pairs)
    sub_n = min(len(y_true), 250)
    dom_acc = pairwise_dominance_accuracy(y_true[:sub_n], y_pred[:sub_n])

    # Top-k recall by equal-weight normalized scalarization
    score_true = yt_n[:, 0] + yt_n[:, 1]
    score_pred = yp_n[:, 0] + yp_n[:, 1]
    k = min(top_k, len(y_true))
    true_top = set(np.argsort(-score_true)[:k].tolist())
    pred_top = set(np.argsort(-score_pred)[:k].tolist())
    top_k_recall = len(true_top & pred_top) / max(k, 1)

    # Local error near true Pareto front (top 10% closest to true ND front)
    nd_idx = pareto_front_indices(yt_n)
    nd_pts = yt_n[nd_idx]
    dists = np.min(
        np.linalg.norm(yt_n[:, None, :] - nd_pts[None, :, :], axis=2), axis=1
    )
    near_k = max(10, len(y_true) // 10)
    near_idx = np.argsort(dists)[:near_k]
    pareto_local_norm_rmse = float(
        np.sqrt(np.mean((yp_n[near_idx] - yt_n[near_idx]) ** 2))
    )

    # Uncertainty calibration: correlation between predicted std and absolute error
    abs_err = np.mean(np.abs(yp_n - yt_n), axis=1)
    pred_unc = np.mean(y_std / span[None, :], axis=1)
    unc_spearman = spearman_rho(abs_err, pred_unc)

    return {
        "rmse_obj0": rmse_0,
        "rmse_obj1": rmse_1,
        "mae_obj0": mae_0,
        "mae_obj1": mae_1,
        "norm_rmse": norm_rmse,
        "spearman_obj0": rho_0,
        "spearman_obj1": rho_1,
        "spearman_mean": 0.5 * (rho_0 + rho_1),
        "pairwise_dominance_acc": dom_acc,
        "top20_recall": top_k_recall,
        "pareto_local_norm_rmse": pareto_local_norm_rmse,
        "uncertainty_error_spearman": unc_spearman,
    }


def run_phase3_offline_eval(
    *,
    config_path: Path,
    dataset_dir: Path,
    output_dir: Path,
    epochs: int = 40,
    seed: int = 2026,
) -> Path:
    t0 = time.perf_counter()
    cfg = FrozenExperimentConfig.load(config_path)
    p5, p7, rel_diff = verify_parameter_budget_parity(
        k_channels=cfg.primary.bottleneck_channels_k, out_dim=2
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Phase 3 offline eval on {device} | #5={p5} params, #7={p7} params (diff={rel_diff:.2%})"
    )

    summary_df = pd.read_parquet(dataset_dir / "candidate_summary.parquet")
    grid = default_placement_grid(cfg.bounds)
    terrain_cache: dict[
        tuple[str, int],
        tuple[TerrainInstance, NDArray[np.float32], NDArray[np.float32]],
    ] = {}

    train_full_df = summary_df[summary_df["partition"] == "train"].reset_index(
        drop=True
    )
    eval_dfs = {
        "validation": summary_df[summary_df["partition"] == "validation"].reset_index(
            drop=True
        ),
        "test": summary_df[summary_df["partition"] == "test"].reset_index(drop=True),
        "ood": summary_df[summary_df["partition"] == "ood"].reset_index(drop=True),
    }

    print("Encoding terrain and placement tensors...")
    eval_tensors = {
        part: _load_partition_tensors(df, grid, cfg.objectives, terrain_cache)
        for part, df in eval_dfs.items()
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    results_table: list[dict[str, Any]] = []
    for n_per_terrain in cfg.h1c_training_sizes:
        sub_train = train_full_df[
            train_full_df["candidate_index"] < n_per_terrain
        ].reset_index(drop=True)
        tr_raw, tr_pl, tr_ana, tr_agg, tr_y = _load_partition_tensors(
            sub_train, grid, cfg.objectives, terrain_cache
        )
        print(
            f"\n=== Training size N={n_per_terrain}/terrain (total train={len(sub_train)}) ==="
        )
        for kind in ALL_ML_MODELS:
            t_m = time.perf_counter()
            ensemble = train_deep_ensemble(
                cast(ModelKind, kind),
                raw_terrain=tr_raw,
                placement_grid=tr_pl,
                analytical_vmap=tr_ana,
                agg_features=tr_agg,
                targets=tr_y,
                ensemble_size=cfg.primary.ensemble_size,
                k_channels=cfg.primary.bottleneck_channels_k,
                epochs=epochs,
                batch_size=64,
                lr=1e-3,
                weight_decay=1e-4,
                tv_weight=1e-3,
                seed=seed,
                device=device,
            )
            train_sec = time.perf_counter() - t_m
            n_params = count_trainable_parameters(ensemble.models[0])

            # Save full-data (N=1600) checkpoints for Phase 5 H5 intervention analysis.
            if n_per_terrain == max(cfg.h1c_training_sizes):
                torch.save(
                    {
                        "kind": kind,
                        "k_channels": cfg.primary.bottleneck_channels_k,
                        "agg_in_dim": tr_agg.shape[1],
                        "y_mean": ensemble.y_mean,
                        "y_std": ensemble.y_std,
                        "agg_mean": ensemble.agg_mean,
                        "agg_std": ensemble.agg_std,
                        "state_dicts": [m.state_dict() for m in ensemble.models],
                    },
                    ckpt_dir / f"{kind}_N{n_per_terrain}.pt",
                )

            row_entry: dict[str, Any] = {
                "model": kind,
                "n_per_terrain": n_per_terrain,
                "total_train_candidates": len(sub_train),
                "params_per_member": n_params,
                "ensemble_size": cfg.primary.ensemble_size,
                "train_seconds": round(train_sec, 3),
                "metrics": {},
            }
            for part_name, (
                ev_raw,
                ev_pl,
                ev_ana,
                ev_agg,
                ev_y,
            ) in eval_tensors.items():
                pred_mean, pred_std = ensemble.predict(ev_raw, ev_pl, ev_ana, ev_agg)
                row_entry["metrics"][part_name] = _evaluate_predictions(
                    ev_y.astype(np.float64),
                    pred_mean,
                    pred_std,
                    norm_min=cfg.regret_normalization_min,
                    norm_max=cfg.regret_normalization_max,
                )
            results_table.append(row_entry)
            tm = row_entry["metrics"]["test"]
            om = row_entry["metrics"]["ood"]
            print(
                f"  {kind:24s} ({n_params:6d}p, {train_sec:4.1f}s) | "
                f"test: nRMSE={tm['norm_rmse']:.4f} rho={tm['spearman_mean']:.3f} "
                f"dom={tm['pairwise_dominance_acc']:.3f} top20={tm['top20_recall']:.2f} | "
                f"ood: nRMSE={om['norm_rmse']:.4f} rho={om['spearman_mean']:.3f} "
                f"dom={om['pairwise_dominance_acc']:.3f}"
            )

    out_json = output_dir / "phase3_offline_eval.json"
    out_json.write_text(
        json.dumps(
            {
                "phase": "phase3_offline_eval",
                "rules_version": cfg.rules_version,
                "dataset_schema_version": cfg.dataset_schema_version,
                "device": str(device),
                "parameter_parity": {
                    "model5_direct_spatial_cnn": p5,
                    "model7_learned_value_map": p7,
                    "relative_diff": rel_diff,
                },
                "epochs": epochs,
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
                "results": results_table,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nPhase 3 complete in {time.perf_counter() - t0:.2f}s -> {out_json}")
    return out_json


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Phase 3 offline surrogate evaluation."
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
        "--output-dir",
        type=Path,
        default=_ROOT / "artifacts" / "surrogate_v1" / "phase3_offline_v1",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    run_phase3_offline_eval(
        config_path=args.config,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
