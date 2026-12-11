"""Phase 3: Offline evaluation of v2 surrogate models #4-#9 on GPU (.venv-ml)."""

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
from experiments.surrogate_v1.metrics import (
    pairwise_dominance_accuracy,
    pareto_front_indices,
    spearman_rho,
)
from experiments.surrogate_v1.terrains import (
    TerrainFamily,
    TerrainInstance,
    generate_terrain_instance,
)
from experiments.surrogate_v2.config import FrozenExperimentConfigV2
from experiments.surrogate_v2.features import (
    extract_aggregate_features_v2,
    placement_v2_to_dual_grid_tensor,
)
from experiments.surrogate_v2.models_torch import (
    ALL_ML_MODELS,
    ModelKind,
    count_trainable_parameters,
    train_deep_ensemble_v2,
    verify_parameter_budget_parity_v2,
)
from experiments.surrogate_v2.placement_grid import (
    PlacementGridV2,
    Team0Placement,
    default_placement_grid_v2,
)


def _load_partition_tensors_v2(
    df: pd.DataFrame,
    grid: PlacementGridV2,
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
        placement = Team0Placement(
            (
                int(row.a_vanguard_cell),
                int(row.a_marksman_cell),
                int(row.a_flanker_cell),
            )
        )
        north_list = json.loads(str(row.north_enemy_cells))
        south_list = json.loads(str(row.south_enemy_cells))
        north_t1 = (int(north_list[0]), int(north_list[1]), int(north_list[2]))
        south_t1 = (int(south_list[0]), int(south_list[1]), int(south_list[2]))

        raw_list.append(raw)
        ana_list.append(ana)
        pl_list.append(
            placement_v2_to_dual_grid_tensor(
                placement, north_t1, south_t1, grid, (raw.shape[1], raw.shape[2])
            )
        )
        agg_list.append(
            extract_aggregate_features_v2(inst, placement, north_t1, south_t1, grid)
        )

    targets = df[[objectives[0], objectives[1]]].to_numpy(dtype=np.float32)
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
    norm_rmse = float(np.sqrt(np.mean((yp_n - yt_n) ** 2)))
    mae_0 = float(np.mean(np.abs(y_pred[:, 0] - y_true[:, 0])))
    mae_1 = float(np.mean(np.abs(y_pred[:, 1] - y_true[:, 1])))
    rho_0 = float(spearman_rho(y_true[:, 0], y_pred[:, 0]))
    rho_1 = float(spearman_rho(y_true[:, 1], y_pred[:, 1]))
    dom_acc = float(pairwise_dominance_accuracy(y_true, y_pred))

    # Top-k recall by mean normalized score
    true_score = yt_n.mean(axis=1)
    pred_score = yp_n.mean(axis=1)
    k = min(top_k, y_true.shape[0])
    top_true = set(np.argsort(-true_score)[:k].tolist())
    top_pred = set(np.argsort(-pred_score)[:k].tolist())
    topk_recall = len(top_true & top_pred) / max(k, 1)

    nd_true = pareto_front_indices(y_true)
    local_nrmse = (
        float(np.sqrt(np.mean((yp_n[nd_true] - yt_n[nd_true]) ** 2)))
        if nd_true.size > 0
        else norm_rmse
    )

    return {
        "rmse_0": rmse_0,
        "rmse_1": rmse_1,
        "norm_rmse": norm_rmse,
        "mae_0": mae_0,
        "mae_1": mae_1,
        "spearman_0": rho_0,
        "spearman_1": rho_1,
        "spearman_mean": 0.5 * (rho_0 + rho_1),
        "pairwise_dominance_acc": dom_acc,
        "topk_recall": float(topk_recall),
        "pareto_local_nrmse": local_nrmse,
        "mean_pred_std": float(np.mean(y_std)),
    }


def run_phase3_v2(
    *,
    frozen_path: Path = Path("experiments/surrogate_v2/frozen_config.json"),
    dataset_path: Path = Path(
        "artifacts/surrogate_v2/phase2_offline_v2/candidates.parquet"
    ),
    output_dir: Path = Path("artifacts/surrogate_v2/phase3_offline_v2"),
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 2026,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    frozen = FrozenExperimentConfigV2.load(frozen_path)
    p5, p7, rel_diff = verify_parameter_budget_parity_v2(
        k_channels=frozen.primary.bottleneck_channels_k, out_dim=2
    )
    print(f"Parameter parity check OK: #5={p5}, #7={p7}, diff={rel_diff:.2%}")

    df = pd.read_parquet(dataset_path)
    grid = default_placement_grid_v2(frozen.bounds)
    terrain_cache: dict[
        tuple[str, int],
        tuple[TerrainInstance, NDArray[np.float32], NDArray[np.float32]],
    ] = {}
    objectives = (frozen.objectives[0], frozen.objectives[1])

    splits_data: dict[str, tuple[NDArray[np.float32], ...]] = {}
    for split_name in ("train", "validation", "test", "ood"):
        sub = df[df["split"] == split_name].reset_index(drop=True)
        splits_data[split_name] = _load_partition_tensors_v2(
            sub, grid, objectives, terrain_cache
        )
        print(f"  Loaded {split_name:10s}: {len(sub)} rows")

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "device": str(device),
        "param_parity": {
            "direct_spatial_cnn": p5,
            "learned_value_map": p7,
            "rel_diff": rel_diff,
        },
        "training_sizes": list(frozen.h1c_training_sizes),
        "models": {},
    }

    tr_raw, tr_pl, tr_ana, tr_agg, tr_y = splits_data["train"]

    for n_per_family in frozen.h1c_training_sizes:
        # Stratified sample n_per_family from each train family (balanced across instances).
        rng = np.random.default_rng(seed + n_per_family)
        selected_indices: list[int] = []
        for fam in frozen.terrain_families_confirmatory[:2]:
            fam_idx = train_df.index[train_df["terrain_family"] == fam].to_numpy()
            chosen = rng.choice(
                fam_idx, size=min(n_per_family, fam_idx.size), replace=False
            )
            selected_indices.extend(chosen.tolist())
        sel = np.array(sorted(selected_indices), dtype=np.intp)
        print(f"\n=== Training size N={n_per_family}/family (total {sel.size}) ===")

        n_key = f"N={n_per_family}"
        results["models"][n_key] = {}

        for kind in ALL_ML_MODELS:
            tm0 = time.perf_counter()
            ens = train_deep_ensemble_v2(
                cast(ModelKind, kind),
                tr_raw[sel],
                tr_pl[sel],
                tr_ana[sel],
                tr_agg[sel],
                tr_y[sel],
                ensemble_size=frozen.primary.ensemble_size,
                k_channels=frozen.primary.bottleneck_channels_k,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                seed=seed,
                device=device,
            )
            train_sec = time.perf_counter() - tm0
            model_metrics: dict[str, Any] = {
                "trainable_params": count_trainable_parameters(ens.models[0]),
                "train_seconds": train_sec,
                "splits": {},
            }
            for eval_split in ("validation", "test", "ood"):
                eraw, epl, eana, eagg, ey = splits_data[eval_split]
                pred_mean, pred_std = ens.predict(eraw, epl, eana, eagg)
                model_metrics["splits"][eval_split] = _evaluate_predictions(
                    ey.astype(np.float64),
                    pred_mean,
                    pred_std,
                    norm_min=frozen.regret_normalization_min,
                    norm_max=frozen.regret_normalization_max,
                )
            results["models"][n_key][kind] = model_metrics

            # Save checkpoints for N=1600 (used by Phase 5 H5 & warm-start SAEA).
            if n_per_family == max(frozen.h1c_training_sizes):
                ckpt_path = ckpt_dir / f"{kind}_N{n_per_family}.pt"
                torch.save(
                    {
                        "kind": kind,
                        "state_dicts": [m.state_dict() for m in ens.models],
                        "y_mean": ens.y_mean,
                        "y_std": ens.y_std,
                        "agg_mean": ens.agg_mean,
                        "agg_std": ens.agg_std,
                    },
                    ckpt_path,
                )

            tm = model_metrics["splits"]["test"]
            om = model_metrics["splits"]["ood"]
            print(
                f"  {kind:24s} ({train_sec:4.1f}s) "
                f"test: nRMSE={tm['norm_rmse']:.4f} rho={tm['spearman_mean']:+.3f} dom={tm['pairwise_dominance_acc']:.3f} | "
                f"ood: nRMSE={om['norm_rmse']:.4f} rho={om['spearman_mean']:+.3f} dom={om['pairwise_dominance_acc']:.3f}"
            )

    results["elapsed_seconds"] = time.perf_counter() - t0
    out_json = output_dir / "phase3_offline_eval.json"
    out_json.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"\nPhase 3 finished in {results['elapsed_seconds']:.1f}s -> {out_json}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run surrogate v2 Phase 3 offline eval."
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    run_phase3_v2(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)


if __name__ == "__main__":
    main()
