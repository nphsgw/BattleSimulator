"""Phase 5: H5 spatial intervention consistency internal validity test (§7)."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import NDArray

import battlesim as bsm
from battlesim.contracts import BattleResult
from experiments.surrogate_v1.analytical_value_map import (
    encode_raw_terrain,
)
from experiments.surrogate_v1.config import FrozenExperimentConfig
from experiments.surrogate_v1.features import build_batch_tensors
from experiments.surrogate_v1.metrics import (
    aggregate_candidate_objectives,
    spearman_rho,
)
from experiments.surrogate_v1.models_torch import (
    DeepEnsembleSurrogate,
    ModelKind,
    ValueMapSurrogate,
    build_model,
)
from experiments.surrogate_v1.placement_grid import (
    DiscretePlacement,
    default_placement_grid,
    sample_feasible_placements,
)
from experiments.surrogate_v1.runner import EvaluationTask, run_parallel_evaluations
from experiments.surrogate_v1.seeds import default_seed_plan
from experiments.surrogate_v1.terrains import (
    TerrainInstance,
    apply_intervention,
    build_h5_interventions,
    generate_terrain_instance,
)

_ROOT = Path(__file__).resolve().parents[3]


def _load_ensemble_checkpoint(
    ckpt_path: Path, device: torch.device
) -> DeepEnsembleSurrogate:
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    kind = cast(ModelKind, payload["kind"])
    models = []
    for sd in payload["state_dicts"]:
        model = build_model(
            kind,
            agg_in_dim=int(payload["agg_in_dim"]),
            k_channels=int(payload["k_channels"]),
            out_dim=len(payload["y_mean"]),
        ).to(device)
        model.load_state_dict(sd)
        model.eval()
        models.append(model)
    return DeepEnsembleSurrogate(
        kind=kind,
        models=models,
        y_mean=np.asarray(payload["y_mean"], dtype=np.float32),
        y_std=np.asarray(payload["y_std"], dtype=np.float32),
        agg_mean=np.asarray(payload["agg_mean"], dtype=np.float32),
        agg_std=np.asarray(payload["agg_std"], dtype=np.float32),
        device=device,
    )


@torch.no_grad()
def _predict_with_control(
    ensemble: DeepEnsembleSurrogate,
    terrain: TerrainInstance,
    placements: list[DiscretePlacement],
    *,
    grid,
    mode: str,
    foreign_raw: NDArray[np.float32] | None = None,
    shuffle_perm: torch.Tensor | None = None,
) -> NDArray[np.float64]:
    """Predict mean objectives under proposed / control(a) shuffled / control(b) foreign map."""
    raw_b, pl_b, ana_b, agg_b = build_batch_tensors(terrain, placements, grid)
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
        assert isinstance(model, ValueMapSurrogate)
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
    delta_true: NDArray[np.float64],
    delta_prop: NDArray[np.float64],
    delta_ctrl: NDArray[np.float64],
    *,
    metric_fn,
    n_perm: int = 10000,
    seed: int = 2026,
) -> dict[str, float]:
    """Intervention-level permutation test comparing proposed vs control (§7)."""
    prop_score = float(metric_fn(delta_true, delta_prop))
    ctrl_score = float(metric_fn(delta_true, delta_ctrl))
    obs_diff = prop_score - ctrl_score
    rng = np.random.default_rng(seed)
    n = len(delta_true)
    ge_count = 0
    for _ in range(n_perm):
        perm = rng.permutation(n)
        perm_true = delta_true[perm]
        p_diff = float(metric_fn(perm_true, delta_prop)) - float(
            metric_fn(perm_true, delta_ctrl)
        )
        if p_diff >= obs_diff:
            ge_count += 1
    p_value = (ge_count + 1) / (n_perm + 1)
    return {
        "proposed": prop_score,
        "control": ctrl_score,
        "diff": obs_diff,
        "p_value": float(p_value),
    }


def run_phase5_h5(
    *,
    config_path: Path,
    checkpoint_path: Path,
    output_dir: Path,
    n_placements: int = 20,
    n_seeds: int = 16,
    max_workers: int = 10,
) -> Path:
    t0 = time.perf_counter()
    cfg = FrozenExperimentConfig.load(config_path)
    grid = default_placement_grid(cfg.bounds)
    seed_plan = default_seed_plan(num_runs=cfg.primary.runs_per_condition)
    combat_seeds = seed_plan.holdout_combat_seeds[:n_seeds]
    obj1, obj2 = cfg.objectives

    base_family = "valley_scattered_cover"
    base_terrain = generate_terrain_instance(base_family, 0, bounds=cfg.bounds)
    foreign_terrain = generate_terrain_instance("chokepoint_ood", 0, bounds=cfg.bounds)
    foreign_raw = encode_raw_terrain(foreign_terrain)
    interventions = build_h5_interventions()

    rng = np.random.default_rng(55555)
    placements = sample_feasible_placements(grid, n_placements, rng, unique=True)

    # Evaluate base terrain + all 24 interventions across 20 placements x 16 seeds.
    tasks: list[EvaluationTask] = []
    for placement in placements:
        for s in combat_seeds:
            tasks.append(
                EvaluationTask(
                    terrain_family=base_family,
                    terrain_seed=0,
                    placement=placement,
                    combat_seed=s,
                    scenario_family="h5_base",
                    intervention=None,
                    max_ticks=cfg.max_ticks,
                    stalemate_ticks=cfg.stalemate_ticks,
                )
            )
    for iv in interventions:
        for placement in placements:
            for s in combat_seeds:
                tasks.append(
                    EvaluationTask(
                        terrain_family=base_family,
                        terrain_seed=0,
                        placement=placement,
                        combat_seed=s,
                        scenario_family=f"h5_{iv.kind}",
                        intervention=iv,
                        max_ticks=cfg.max_ticks,
                        stalemate_ticks=cfg.stalemate_ticks,
                    )
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    export_path = output_dir / "h5_interventions_v1.parquet"
    _, results = run_parallel_evaluations(
        tasks,
        output=export_path,
        max_workers=max_workers,
        chunk_size=64,
        manifest_extra={
            "phase": "phase5_h5_interventions",
            "base_terrain_family": base_family,
            "n_interventions": len(interventions),
            "n_placements": n_placements,
            "combat_seeds": list(combat_seeds),
        },
    )
    export_issues = bsm.validate_export(export_path)
    result_issues = bsm.validate_results(results)
    if export_issues or result_issues:
        raise RuntimeError(
            f"H5 dataset validation failed: export={export_issues}, results={result_issues}"
        )

    # Group true simulation outcomes by intervention_id (None for base).
    by_iv: dict[str | None, list[BattleResult]] = defaultdict(list)
    for res in results:
        assert res.trial_input is not None
        meta = json.loads(res.trial_input.scenario_json)["terrain_spec"]
        by_iv[meta["intervention_id"]].append(res)

    base_agg = aggregate_candidate_objectives(by_iv[None], focal_team_id=0)
    base_true = np.array([base_agg[obj1], base_agg[obj2]], dtype=np.float64)

    delta_true_list: list[NDArray[np.float64]] = []
    for iv in interventions:
        agg = aggregate_candidate_objectives(by_iv[iv.intervention_id], focal_team_id=0)
        delta_true_list.append(
            np.array([agg[obj1], agg[obj2]], dtype=np.float64) - base_true
        )
    delta_true = np.stack(delta_true_list, axis=0)  # (24, 2)

    # Load trained proposed model #7 and compute predicted deltas under 3 modes.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ensemble = _load_ensemble_checkpoint(checkpoint_path, device)
    gen = torch.Generator().manual_seed(9999)
    shuffle_perm = torch.randperm(40 * 40, generator=gen).to(device)

    preds_by_mode: dict[str, NDArray[np.float64]] = {}
    for mode in ("proposed", "control_a_shuffled", "control_b_foreign"):
        base_pred = np.mean(
            _predict_with_control(
                ensemble,
                base_terrain,
                placements,
                grid=grid,
                mode=mode,
                foreign_raw=foreign_raw,
                shuffle_perm=shuffle_perm,
            ),
            axis=0,
        )
        iv_deltas: list[NDArray[np.float64]] = []
        for iv in interventions:
            derived = apply_intervention(base_terrain, iv)
            iv_pred = np.mean(
                _predict_with_control(
                    ensemble,
                    derived,
                    placements,
                    grid=grid,
                    mode=mode,
                    foreign_raw=foreign_raw,
                    shuffle_perm=shuffle_perm,
                ),
                axis=0,
            )
            iv_deltas.append(iv_pred - base_pred)
        preds_by_mode[mode] = np.stack(iv_deltas, axis=0)

    # Run 10,000-iteration permutation tests per objective vs controls (a) and (b).
    test_results: dict[str, Any] = {}
    for idx, obj_name in enumerate((obj1, obj2)):
        dt = delta_true[:, idx]
        dp = preds_by_mode["proposed"][:, idx]
        da = preds_by_mode["control_a_shuffled"][:, idx]
        db = preds_by_mode["control_b_foreign"][:, idx]
        test_results[obj_name] = {
            "vs_control_a_shuffled": {
                "spearman": _permutation_test_diff(
                    dt, dp, da, metric_fn=spearman_rho, seed=2026 + idx
                ),
                "sign_agreement": _permutation_test_diff(
                    dt, dp, da, metric_fn=_sign_agreement, seed=3026 + idx
                ),
            },
            "vs_control_b_foreign": {
                "spearman": _permutation_test_diff(
                    dt, dp, db, metric_fn=spearman_rho, seed=4026 + idx
                ),
                "sign_agreement": _permutation_test_diff(
                    dt, dp, db, metric_fn=_sign_agreement, seed=5026 + idx
                ),
            },
        }

    out_path = output_dir / "h5_intervention_results.json"
    out_path.write_text(
        json.dumps(
            {
                "phase": "phase5_h5_interventions",
                "rules_version": cfg.rules_version,
                "dataset_schema_version": cfg.dataset_schema_version,
                "base_terrain": base_family,
                "n_interventions": len(interventions),
                "n_placements": n_placements,
                "n_combat_seeds": len(combat_seeds),
                "attenuation_bias_note": (
                    "Observed Spearman correlations are lower bounds under finite-seed "
                    f"Monte Carlo noise ({len(combat_seeds)} seeds/intervention >= primary)."
                ),
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
                "results": test_results,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Phase 5 H5 complete in {time.perf_counter() - t0:.2f}s -> {out_path}")
    print(json.dumps(test_results, indent=2))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Phase 5 H5 spatial intervention test."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_ROOT / "experiments" / "surrogate_v1" / "frozen_config.json",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=_ROOT
        / "artifacts"
        / "surrogate_v1"
        / "phase3_offline_v1"
        / "checkpoints"
        / "learned_value_map_N1600.pt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_ROOT / "artifacts" / "surrogate_v1" / "phase5_h5_v1",
    )
    parser.add_argument("--n-placements", type=int, default=20)
    parser.add_argument("--n-seeds", type=int, default=16)
    parser.add_argument("--max-workers", type=int, default=10)
    args = parser.parse_args()
    run_phase5_h5(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        n_placements=args.n_placements,
        n_seeds=args.n_seeds,
        max_workers=args.max_workers,
    )


if __name__ == "__main__":
    main()
