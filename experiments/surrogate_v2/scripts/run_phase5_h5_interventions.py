"""Phase 5: H5 spatial intervention consistency across 3 terrains for surrogate v2."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import NDArray

from experiments.surrogate_v1.analytical_value_map import encode_raw_terrain
from experiments.surrogate_v1.metrics import spearman_rho
from experiments.surrogate_v1.seeds import default_seed_plan
from experiments.surrogate_v1.terrains import (
    TerrainFamily,
    TerrainInstance,
    apply_intervention,
    build_h5_interventions,
    generate_terrain_instance,
)
from experiments.surrogate_v2.config import FrozenExperimentConfigV2
from experiments.surrogate_v2.features import build_batch_tensors_v2
from experiments.surrogate_v2.metrics import aggregate_candidate_objectives_v2
from experiments.surrogate_v2.models_torch import (
    DeepEnsembleSurrogateV2,
    ModelKind,
    ValueMapSurrogateV2,
    build_model_v2,
)
from experiments.surrogate_v2.placement_grid import (
    PlacementGridV2,
    Team0Placement,
    default_placement_grid_v2,
    sample_feasible_team0_placements,
    select_dual_enemy_formations,
)
from experiments.surrogate_v2.runner import (
    EvaluationTaskV2,
    run_parallel_v2_evaluations,
)

H5_TERRAINS_V2: tuple[TerrainFamily, ...] = (
    "valley_scattered_cover",
    "ridge_flank",
    "chokepoint_ood",
)


def _load_v2_checkpoint(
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


@torch.no_grad()
def _predict_with_control_v2(
    ensemble: DeepEnsembleSurrogateV2,
    terrain: TerrainInstance,
    placements: list[Team0Placement],
    *,
    north_t1: tuple[int, int, int],
    south_t1: tuple[int, int, int],
    grid: PlacementGridV2,
    mode: str,
    foreign_raw: NDArray[np.float32] | None = None,
    shuffle_perm: torch.Tensor | None = None,
) -> NDArray[np.float64]:
    raw_b, pl_b, ana_b, agg_b = build_batch_tensors_v2(
        terrain, placements, grid, north_t1=north_t1, south_t1=south_t1
    )
    if mode == "proposed":
        mean, _ = ensemble.predict(raw_b, pl_b, ana_b, agg_b)
        return mean

    norm_agg = (agg_b - ensemble.agg_mean) / ensemble.agg_std
    t_raw = torch.from_numpy(raw_b).to(ensemble.device)
    t_pl = torch.from_numpy(pl_b).to(ensemble.device)
    t_ana = torch.from_numpy(ana_b).to(ensemble.device)
    t_agg = torch.from_numpy(norm_agg).to(ensemble.device)

    member_preds: list[NDArray[np.float64]] = []
    for model in ensemble.models:
        assert isinstance(model, ValueMapSurrogateV2)
        if mode == "control_a_shuffled":
            vmap = model.compute_value_map(t_raw)
            b, c, h, w = vmap.shape
            assert shuffle_perm is not None
            vmap = vmap.reshape(b, c, h * w)[:, :, shuffle_perm].reshape(b, c, h, w)
        elif mode == "control_b_foreign":
            assert foreign_raw is not None
            f_batch = np.broadcast_to(foreign_raw[None, ...], raw_b.shape).copy()
            vmap = model.compute_value_map(
                torch.from_numpy(f_batch).to(ensemble.device)
            )
        else:
            raise ValueError(f"unknown mode: {mode}")
        out = (
            model(t_raw, t_pl, t_ana, t_agg, override_vmap=vmap)
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        member_preds.append(out * ensemble.y_std + ensemble.y_mean)
    return np.mean(np.stack(member_preds, axis=0), axis=0)


def _sign_agreement(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    return float(np.mean(np.sign(a) == np.sign(b)))


def _permutation_test_diff(
    true_deltas: NDArray[np.float64],
    prop_deltas: NDArray[np.float64],
    ctrl_deltas: NDArray[np.float64],
    *,
    metric: str,
    n_perm: int = 10000,
    seed: int = 42,
) -> tuple[float, float]:
    fn = spearman_rho if metric == "spearman" else _sign_agreement
    obs_diff = float(fn(true_deltas, prop_deltas) - fn(true_deltas, ctrl_deltas))
    rng = np.random.default_rng(seed)
    ge_count = 0
    for _ in range(n_perm):
        perm = rng.permutation(true_deltas.shape[0])
        t_perm = true_deltas[perm]
        diff = float(fn(t_perm, prop_deltas) - fn(t_perm, ctrl_deltas))
        if diff >= obs_diff - 1e-12:
            ge_count += 1
    p_val = (ge_count + 1) / (n_perm + 1)
    return obs_diff, float(p_val)


def run_phase5_h5_v2(
    *,
    frozen_path: Path = Path("experiments/surrogate_v2/frozen_config.json"),
    ckpt_path: Path = Path(
        "artifacts/surrogate_v2/phase3_offline_v2/checkpoints/learned_value_map_N1600.pt"
    ),
    output_dir: Path = Path("artifacts/surrogate_v2/phase5_h5_v2"),
    terrains: tuple[TerrainFamily, ...] = H5_TERRAINS_V2,
    num_placements: int = 20,
    seeds_per_formation: int = 8,
    n_perm: int = 10000,
    max_workers: int = 10,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = FrozenExperimentConfigV2.load(frozen_path)
    grid = default_placement_grid_v2(cfg.bounds)
    seed_plan = default_seed_plan(num_runs=cfg.primary.runs_per_condition)
    ho_n = seed_plan.holdout_combat_seeds[:seeds_per_formation]
    ho_s = seed_plan.holdout_combat_seeds[32 : 32 + seeds_per_formation]
    interventions = build_h5_interventions()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ensemble = _load_v2_checkpoint(ckpt_path, cfg, device)
    foreign_terrain = generate_terrain_instance(
        "terraced_fortress_ood", 0, bounds=cfg.bounds
    )
    foreign_raw = encode_raw_terrain(foreign_terrain)
    gen = torch.Generator().manual_seed(99991)
    shuffle_perm = torch.randperm(40 * 40, generator=gen).to(device)

    per_terrain_results: dict[str, Any] = {}

    for t_idx, family in enumerate(terrains):
        tf0 = time.perf_counter()
        base_terrain = generate_terrain_instance(family, 0, bounds=cfg.bounds)
        north_t1, south_t1 = select_dual_enemy_formations(base_terrain, grid)
        placements = sample_feasible_team0_placements(
            grid, num_placements, np.random.default_rng(5050 + t_idx)
        )

        # Evaluate base + 24 interventions on hold-out seeds (north + south).
        all_specs = [None, *interventions]
        tasks: list[EvaluationTaskV2] = []
        for inter in all_specs:
            for p in placements:
                for s in ho_n:
                    tasks.append(
                        EvaluationTaskV2(
                            family,
                            0,
                            p,
                            s,
                            enemy_formation="north",
                            intervention=inter,
                            max_ticks=cfg.max_ticks,
                            stalemate_ticks=cfg.stalemate_ticks,
                        )
                    )
                for s in ho_s:
                    tasks.append(
                        EvaluationTaskV2(
                            family,
                            0,
                            p,
                            s,
                            enemy_formation="south",
                            intervention=inter,
                            max_ticks=cfg.max_ticks,
                            stalemate_ticks=cfg.stalemate_ticks,
                        )
                    )
        sim_results = run_parallel_v2_evaluations(tasks, max_workers=max_workers)
        per_cand = seeds_per_formation * 2
        per_spec = num_placements * per_cand

        true_means: list[NDArray[np.float64]] = []
        for spec_i in range(len(all_specs)):
            spec_vals = np.empty((num_placements, 2), dtype=np.float64)
            offset_spec = spec_i * per_spec
            for p_i in range(num_placements):
                start = offset_spec + p_i * per_cand
                res_n = sim_results[start : start + seeds_per_formation]
                res_s = sim_results[start + seeds_per_formation : start + per_cand]
                spec_vals[p_i, 0] = aggregate_candidate_objectives_v2(
                    res_n, max_ticks=cfg.max_ticks
                )["net_durability_margin"]
                spec_vals[p_i, 1] = aggregate_candidate_objectives_v2(
                    res_s, max_ticks=cfg.max_ticks
                )["net_durability_margin"]
            true_means.append(np.mean(spec_vals, axis=0))

        base_true = true_means[0]
        true_deltas = np.stack([m - base_true for m in true_means[1:]], axis=0)

        # Model predictions under proposed / control(a) / control(b)
        mode_deltas: dict[str, NDArray[np.float64]] = {}
        for mode in ("proposed", "control_a_shuffled", "control_b_foreign"):
            base_pred = np.mean(
                _predict_with_control_v2(
                    ensemble,
                    base_terrain,
                    placements,
                    north_t1=north_t1,
                    south_t1=south_t1,
                    grid=grid,
                    mode=mode,
                    foreign_raw=foreign_raw,
                    shuffle_perm=shuffle_perm,
                ),
                axis=0,
            )
            deltas = []
            for inter in interventions:
                derived = apply_intervention(base_terrain, inter)
                pred = np.mean(
                    _predict_with_control_v2(
                        ensemble,
                        derived,
                        placements,
                        north_t1=north_t1,
                        south_t1=south_t1,
                        grid=grid,
                        mode=mode,
                        foreign_raw=foreign_raw,
                        shuffle_perm=shuffle_perm,
                    ),
                    axis=0,
                )
                deltas.append(pred - base_pred)
            mode_deltas[mode] = np.stack(deltas, axis=0)

        obj_reports: dict[str, Any] = {}
        for obj_idx, obj_name in enumerate(cfg.objectives):
            td = true_deltas[:, obj_idx]
            pd_prop = mode_deltas["proposed"][:, obj_idx]
            pd_a = mode_deltas["control_a_shuffled"][:, obj_idx]
            pd_b = mode_deltas["control_b_foreign"][:, obj_idx]

            _, p_rho_a = _permutation_test_diff(
                td, pd_prop, pd_a, metric="spearman", n_perm=n_perm, seed=101 + obj_idx
            )
            _, p_rho_b = _permutation_test_diff(
                td, pd_prop, pd_b, metric="spearman", n_perm=n_perm, seed=201 + obj_idx
            )
            _, p_sgn_a = _permutation_test_diff(
                td, pd_prop, pd_a, metric="sign", n_perm=n_perm, seed=301 + obj_idx
            )
            _, p_sgn_b = _permutation_test_diff(
                td, pd_prop, pd_b, metric="sign", n_perm=n_perm, seed=401 + obj_idx
            )
            obj_reports[obj_name] = {
                "proposed_spearman": float(spearman_rho(td, pd_prop)),
                "proposed_sign_agreement": _sign_agreement(td, pd_prop),
                "control_a_spearman": float(spearman_rho(td, pd_a)),
                "control_a_sign_agreement": _sign_agreement(td, pd_a),
                "p_perm_spearman_vs_control_a": p_rho_a,
                "p_perm_sign_vs_control_a": p_sgn_a,
                "control_b_spearman": float(spearman_rho(td, pd_b)),
                "control_b_sign_agreement": _sign_agreement(td, pd_b),
                "p_perm_spearman_vs_control_b": p_rho_b,
                "p_perm_sign_vs_control_b": p_sgn_b,
            }
            print(
                f"  [{family:22s}] {obj_name:32s}: "
                f"prop_rho={obj_reports[obj_name]['proposed_spearman']:+.3f} "
                f"(sgn={obj_reports[obj_name]['proposed_sign_agreement'] * 100:4.1f}%) | "
                f"ctrlA_rho={obj_reports[obj_name]['control_a_spearman']:+.3f} (p={p_rho_a:.4f}) | "
                f"ctrlB_rho={obj_reports[obj_name]['control_b_spearman']:+.3f} (p={p_rho_b:.4f})"
            )

        per_terrain_results[family] = {
            "elapsed_seconds": time.perf_counter() - tf0,
            "objectives": obj_reports,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "checkpoint": str(ckpt_path),
        "interventions_count": len(interventions),
        "placements_per_terrain": num_placements,
        "seeds_per_formation": seeds_per_formation,
        "permutations": n_perm,
        "elapsed_seconds": time.perf_counter() - t0,
        "terrains": per_terrain_results,
    }
    out_path = output_dir / "h5_intervention_results.json"
    out_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Phase 5 H5 v2 saved in {summary['elapsed_seconds']:.1f}s -> {out_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run surrogate v2 Phase 5 H5 test.")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--permutations", type=int, default=10000)
    args = parser.parse_args()
    run_phase5_h5_v2(max_workers=args.workers, n_perm=args.permutations)


if __name__ == "__main__":
    main()
