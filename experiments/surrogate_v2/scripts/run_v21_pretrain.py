"""v2.1 Pretraining pipeline: generate 6-family train dataset and pretrain #4/#5/#6/#7."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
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
from experiments.surrogate_v1.seeds import default_seed_plan
from experiments.surrogate_v1.terrains import TerrainInstance
from experiments.surrogate_v2.config import FrozenExperimentConfigV2
from experiments.surrogate_v2.features import (
    extract_aggregate_features_v2,
    placement_v2_to_dual_grid_tensor,
)
from experiments.surrogate_v2.metrics import aggregate_candidate_objectives_v2
from experiments.surrogate_v2.models_torch import (
    ModelKind,
    count_trainable_parameters,
    train_deep_ensemble_v2,
    verify_parameter_budget_parity_v2,
)
from experiments.surrogate_v2.placement_grid import (
    PlacementGridV2,
    Team0Placement,
    default_placement_grid_v2,
    sample_feasible_team0_placements,
    select_dual_enemy_formations,
)
from experiments.surrogate_v2.runner import evaluate_team0_trial
from experiments.surrogate_v2.scripts.run_phase3_offline_eval import (
    _evaluate_predictions,
)
from experiments.surrogate_v2.terrains_v21 import (
    V21_EVAL_FAMILIES,
    V21_TRAIN_FAMILIES,
    V21TerrainFamily,
    generate_terrain_v21,
)

V21_MODELS: tuple[ModelKind, ...] = (
    "aggregate_mlp",
    "direct_spatial_cnn",
    "analytical_value_map",
    "learned_value_map",
)


def _eval_v21_chunk(
    args: tuple[
        V21TerrainFamily,
        int,
        list[Team0Placement],
        tuple[int, int, int],
        tuple[int, int, int],
        tuple[int, ...],
        int,
        int,
    ],
) -> list[tuple[float, float, float, float]]:
    family, inst_seed, placements, north_t1, south_t1, seeds, max_ticks, stale_ticks = (
        args
    )
    grid = default_placement_grid_v2()
    terrain = generate_terrain_v21(family, inst_seed)
    out: list[tuple[float, float, float, float]] = []
    for p in placements:
        res_n = [
            evaluate_team0_trial(
                terrain,
                p,
                s,
                grid=grid,
                team1_indices=north_t1,
                max_ticks=max_ticks,
                stalemate_ticks=stale_ticks,
            )
            for s in seeds
        ]
        res_s = [
            evaluate_team0_trial(
                terrain,
                p,
                s,
                grid=grid,
                team1_indices=south_t1,
                max_ticks=max_ticks,
                stalemate_ticks=stale_ticks,
            )
            for s in seeds
        ]
        an = aggregate_candidate_objectives_v2(res_n, max_ticks=max_ticks)
        as_ = aggregate_candidate_objectives_v2(res_s, max_ticks=max_ticks)
        out.append(
            (
                an["net_durability_margin"],
                as_["net_durability_margin"],
                0.5 * (an["undecided_rate"] + as_["undecided_rate"]),
                0.5 * (an["stalemate_rate"] + as_["stalemate_rate"]),
            )
        )
    return out


def generate_v21_train_dataset(
    *,
    cfg: FrozenExperimentConfigV2,
    output_path: Path,
    instances_per_family: int = 4,
    candidates_per_instance: int = 200,
    seeds_per_formation: int = 6,
    max_workers: int = 10,
) -> pd.DataFrame:
    if output_path.exists():
        print(f"Reusing existing v2.1 train dataset: {output_path}")
        return pd.read_parquet(output_path)

    t0 = time.perf_counter()
    grid = default_placement_grid_v2(cfg.bounds)
    seed_plan = default_seed_plan(num_runs=cfg.primary.runs_per_condition)
    train_seeds = seed_plan.train_combat_seeds[:seeds_per_formation]
    rows: list[dict[str, object]] = []

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for family in V21_TRAIN_FAMILIES:
            for inst_seed in range(instances_per_family):
                rng_seed = int.from_bytes(
                    hashlib.sha256(f"v21_train:{family}:{inst_seed}".encode()).digest()[
                        :8
                    ],
                    "little",
                )
                rng = np.random.default_rng(rng_seed)
                placements = sample_feasible_team0_placements(
                    grid, candidates_per_instance, rng
                )
                terrain = generate_terrain_v21(family, inst_seed, bounds=cfg.bounds)
                north_t1, south_t1 = select_dual_enemy_formations(terrain, grid)
                chunks = [
                    (
                        family,
                        inst_seed,
                        placements[i : i + 20],
                        north_t1,
                        south_t1,
                        train_seeds,
                        cfg.max_ticks,
                        cfg.stalemate_ticks,
                    )
                    for i in range(0, len(placements), 20)
                ]
                evaluated = [
                    item
                    for sub in executor.map(_eval_v21_chunk, chunks)
                    for item in sub
                ]
                for p, (mn, ms, undec, stale) in zip(
                    placements, evaluated, strict=True
                ):
                    rows.append(
                        {
                            "terrain_family": family,
                            "terrain_seed": inst_seed,
                            "a_vanguard_cell": p.indices[0],
                            "a_marksman_cell": p.indices[1],
                            "a_flanker_cell": p.indices[2],
                            "north_enemy_cells": json.dumps(list(north_t1)),
                            "south_enemy_cells": json.dumps(list(south_t1)),
                            "net_durability_margin_vs_north": mn,
                            "net_durability_margin_vs_south": ms,
                            "undecided_rate": undec,
                            "stalemate_rate": stale,
                        }
                    )
            fam_rows = [r for r in rows if r["terrain_family"] == family]
            stale_mean = float(np.mean([float(r["stalemate_rate"]) for r in fam_rows]))  # type: ignore[arg-type]
            print(
                f"  [train] {family:22s}: {len(fam_rows)} candidates (stale={stale_mean * 100:.2f}%)",
                flush=True,
            )

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    print(
        f"v2.1 train dataset saved ({len(df)} candidates, "
        f"{time.perf_counter() - t0:.1f}s) -> {output_path}"
    )
    return df


def _load_v21_tensors(
    df: pd.DataFrame,
    grid: PlacementGridV2,
    objectives: tuple[str, str],
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
]:
    cache: dict[
        tuple[str, int],
        tuple[TerrainInstance, NDArray[np.float32], NDArray[np.float32]],
    ] = {}
    raw_list, pl_list, ana_list, agg_list = [], [], [], []
    for row in df.itertuples(index=False):
        key = (str(row.terrain_family), int(row.terrain_seed))
        if key not in cache:
            inst = generate_terrain_v21(
                cast(V21TerrainFamily, key[0]), key[1], bounds=grid.bounds
            )
            cache[key] = (
                inst,
                encode_raw_terrain(inst),
                compute_analytical_value_map(inst),
            )
        inst, raw, ana = cache[key]
        placement = Team0Placement(
            (
                int(row.a_vanguard_cell),
                int(row.a_marksman_cell),
                int(row.a_flanker_cell),
            )
        )
        nl = json.loads(str(row.north_enemy_cells))
        sl = json.loads(str(row.south_enemy_cells))
        north_t1 = (int(nl[0]), int(nl[1]), int(nl[2]))
        south_t1 = (int(sl[0]), int(sl[1]), int(sl[2]))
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


def run_v21_pretrain(
    *,
    frozen_path: Path = Path("experiments/surrogate_v2/frozen_config.json"),
    v2_eval_dataset: Path = Path(
        "artifacts/surrogate_v2/phase2_offline_v2/candidates.parquet"
    ),
    output_dir: Path = Path("artifacts/surrogate_v21"),
    epochs: int = 50,
    max_workers: int = 10,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = FrozenExperimentConfigV2.load(frozen_path)
    p5, p7, rel_diff = verify_parameter_budget_parity_v2(
        k_channels=cfg.primary.bottleneck_channels_k, out_dim=2
    )
    print(f"Parameter parity OK: #5={p5}, #7={p7}, diff={rel_diff:.2%}")

    train_df = generate_v21_train_dataset(
        cfg=cfg,
        output_path=output_dir / "train_6fam.parquet",
        max_workers=max_workers,
    )
    eval_df_all = pd.read_parquet(v2_eval_dataset)
    grid = default_placement_grid_v2(cfg.bounds)
    objectives = (cfg.objectives[0], cfg.objectives[1])

    tr_raw, tr_pl, tr_ana, tr_agg, tr_y = _load_v21_tensors(train_df, grid, objectives)
    eval_tensors = {
        fam: _load_v21_tensors(
            eval_df_all[eval_df_all["terrain_family"] == fam].reset_index(drop=True),
            grid,
            objectives,
        )
        for fam in V21_EVAL_FAMILIES
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "train_families": list(V21_TRAIN_FAMILIES),
        "eval_families": list(V21_EVAL_FAMILIES),
        "train_candidates": int(len(train_df)),
        "models": {},
    }

    for kind in V21_MODELS:
        tm0 = time.perf_counter()
        ens = train_deep_ensemble_v2(
            kind,
            tr_raw,
            tr_pl,
            tr_ana,
            tr_agg,
            tr_y,
            ensemble_size=cfg.primary.ensemble_size,
            k_channels=cfg.primary.bottleneck_channels_k,
            epochs=epochs,
            batch_size=64,
            lr=1e-3,
            seed=20261,
            device=device,
        )
        train_sec = time.perf_counter() - tm0
        torch.save(
            {
                "kind": kind,
                "state_dicts": [m.state_dict() for m in ens.models],
                "y_mean": ens.y_mean,
                "y_std": ens.y_std,
                "agg_mean": ens.agg_mean,
                "agg_std": ens.agg_std,
            },
            ckpt_dir / f"{kind}_6fam.pt",
        )
        fam_metrics: dict[str, Any] = {}
        for fam in V21_EVAL_FAMILIES:
            eraw, epl, eana, eagg, ey = eval_tensors[fam]
            pm, ps = ens.predict(eraw, epl, eana, eagg)
            fam_metrics[fam] = _evaluate_predictions(
                ey.astype(np.float64),
                pm,
                ps,
                norm_min=cfg.regret_normalization_min,
                norm_max=cfg.regret_normalization_max,
            )
        report["models"][kind] = {
            "trainable_params": count_trainable_parameters(ens.models[0]),
            "train_seconds": train_sec,
            "unseen_eval": fam_metrics,
        }
        v = fam_metrics["valley_scattered_cover"]
        c = fam_metrics["chokepoint_ood"]
        tf = fam_metrics["terraced_fortress_ood"]
        print(
            f"  {kind:22s} ({train_sec:4.1f}s) | "
            f"valley: nRMSE={v['norm_rmse']:.4f} rho={v['spearman_mean']:+.3f} | "
            f"choke: nRMSE={c['norm_rmse']:.4f} rho={c['spearman_mean']:+.3f} | "
            f"fort: nRMSE={tf['norm_rmse']:.4f} rho={tf['spearman_mean']:+.3f}"
        )

    report["elapsed_seconds"] = time.perf_counter() - t0
    out_json = output_dir / "pretrain_offline_eval.json"
    out_json.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"v2.1 pretrain & offline eval done in {report['elapsed_seconds']:.1f}s -> {out_json}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v2.1 6-family pretraining.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run_v21_pretrain(epochs=args.epochs, max_workers=args.workers)


if __name__ == "__main__":
    main()
