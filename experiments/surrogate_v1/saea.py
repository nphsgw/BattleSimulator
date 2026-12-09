"""Unified SAEA engine for methods #1-#9 with CRN and hold-out re-evaluation (§8-§10)."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from battlesim.contracts import BattleResult
from experiments.surrogate_v1.analytical_value_map import (
    compute_analytical_value_map,
    encode_raw_terrain,
)
from experiments.surrogate_v1.config import BudgetAllocation, FrozenExperimentConfig
from experiments.surrogate_v1.features import (
    build_batch_tensors,
    extract_aggregate_features,
)
from experiments.surrogate_v1.metrics import (
    additive_epsilon_indicator,
    aggregate_candidate_objectives,
    hypervolume_2d,
    igd_plus,
    objective_diversity_spread,
    pareto_front_indices,
    pareto_regret,
    uniform_2d_weights,
)
from experiments.surrogate_v1.models_torch import (
    ALL_ML_MODELS,
    DeepEnsembleSurrogate,
    ModelKind,
    finetune_deep_ensemble,
    train_deep_ensemble,
)
from experiments.surrogate_v1.nsga2 import generate_offspring, nsga2_select
from experiments.surrogate_v1.placement_grid import (
    DiscretePlacement,
    PlacementGrid,
    default_placement_grid,
    sample_feasible_placements,
)
from experiments.surrogate_v1.runner import EvaluationTask, run_parallel_evaluations
from experiments.surrogate_v1.terrains import (
    TerrainFamily,
    TerrainInstance,
    generate_terrain_instance,
)

SAEAMethod = Literal[
    "random_search",
    "true_nsga2",
    "parego_gp",
    "aggregate_mlp",
    "direct_spatial_cnn",
    "analytical_value_map",
    "learned_value_map",
    "shuffled_value_map",
    "unconstrained_bottleneck",
]

ALL_SAEA_METHODS: tuple[SAEAMethod, ...] = (
    "random_search",
    "true_nsga2",
    "parego_gp",
    *ALL_ML_MODELS,
)


class EvaluationCache:
    """In-memory deterministic cache for (terrain, placement, combat_seeds) evaluations."""

    def __init__(self, cfg: FrozenExperimentConfig, grid: PlacementGrid) -> None:
        self.cfg = cfg
        self.grid = grid
        self._cache: dict[
            tuple[str, int, tuple[int, int, int, int], tuple[int, ...]],
            dict[str, float],
        ] = {}
        self._cell_t0 = {
            (round(x, 4), round(y, 4)): idx
            for idx, (x, y) in enumerate(grid.team0_cells)
        }
        self._cell_t1 = {
            (round(x, 4), round(y, 4)): idx
            for idx, (x, y) in enumerate(grid.team1_cells)
        }

    def evaluate_batch(
        self,
        family: TerrainFamily,
        terrain_seed: int,
        placements: list[DiscretePlacement],
        combat_seeds: tuple[int, ...],
        *,
        max_workers: int = 8,
    ) -> list[dict[str, float]]:
        missing: list[DiscretePlacement] = []
        missing_keys: set[tuple[int, int, int, int]] = set()
        for p in placements:
            ckey = (family, terrain_seed, p.key(), combat_seeds)
            if ckey not in self._cache and p.key() not in missing_keys:
                missing.append(p)
                missing_keys.add(p.key())

        if missing:
            tasks = [
                EvaluationTask(
                    terrain_family=family,
                    terrain_seed=terrain_seed,
                    placement=p,
                    combat_seed=s,
                    scenario_family=f"saea_{family}",
                    max_ticks=self.cfg.max_ticks,
                    stalemate_ticks=self.cfg.stalemate_ticks,
                )
                for p in missing
                for s in combat_seeds
            ]
            _, results = run_parallel_evaluations(
                tasks,
                output=None,
                max_workers=max_workers,
                chunk_size=32,
            )
            grouped: dict[tuple[int, int, int, int], list[BattleResult]] = defaultdict(
                list
            )
            for res in results:
                assert res.trial_input is not None
                coords = {
                    u.unit: (round(u.x, 4), round(u.y, 4))
                    for u in res.trial_input.units
                }
                pkey = (
                    self._cell_t0[coords["a_vanguard"]],
                    self._cell_t0[coords["a_marksman"]],
                    self._cell_t1[coords["b_vanguard"]],
                    self._cell_t1[coords["b_marksman"]],
                )
                grouped[pkey].append(res)
            for pkey, group in grouped.items():
                self._cache[(family, terrain_seed, pkey, combat_seeds)] = (
                    aggregate_candidate_objectives(group, focal_team_id=0)
                )

        return [
            self._cache[(family, terrain_seed, p.key(), combat_seeds)]
            for p in placements
        ]


def _select_parego_gp_batch(
    terrain: TerrainInstance,
    archive_placements: list[DiscretePlacement],
    archive_objs: NDArray[np.float64],
    candidate_pool: list[DiscretePlacement],
    batch_size: int,
    grid: PlacementGrid,
    rng: np.random.Generator,
    *,
    norm_min: tuple[float, float],
    norm_max: tuple[float, float],
    ucb_beta: float = 1.0,
) -> list[DiscretePlacement]:
    """ParEGO-style GP surrogate with random augmented Tchebycheff scalarization (#3)."""
    lo = np.asarray(norm_min, dtype=np.float64)
    hi = np.asarray(norm_max, dtype=np.float64)
    span = np.maximum(hi - lo, 1e-12)

    X_train = np.stack(
        [extract_aggregate_features(terrain, p, grid) for p in archive_placements],
        axis=0,
    ).astype(np.float64)
    X_pool = np.stack(
        [extract_aggregate_features(terrain, p, grid) for p in candidate_pool],
        axis=0,
    ).astype(np.float64)
    mean_x = np.mean(X_train, axis=0, keepdims=True)
    raw_std_x = np.std(X_train, axis=0, keepdims=True)
    std_x = np.where(raw_std_x < 1e-6, 1.0, raw_std_x)
    X_tr_n = (X_train - mean_x) / std_x
    X_pl_n = (X_pool - mean_x) / std_x

    # Random Tchebycheff weight per batch (ParEGO)
    w0 = float(rng.uniform(0.0, 1.0))
    w = np.array([w0, 1.0 - w0], dtype=np.float64)
    y_norm = (archive_objs - lo) / span
    gap = np.maximum(1.0 - y_norm, 0.0)
    # Maximize negative augmented Tchebycheff distance
    y_scalar = -(np.max(w[None, :] * gap, axis=1) + 0.05 * np.sum(gap, axis=1))

    kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
        length_scale=1.0, length_scale_bounds=(1e-2, 1e2), nu=2.5
    ) + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1.0))
    gp = GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        n_restarts_optimizer=1,
        random_state=int(rng.integers(0, 1_000_000)),
    )
    gp.fit(X_tr_n, y_scalar)
    mu, sigma = gp.predict(X_pl_n, return_std=True)
    acq = mu + ucb_beta * sigma
    top_idx = np.argsort(-acq)[:batch_size]
    return [candidate_pool[int(i)] for i in top_idx]


@dataclass(frozen=True)
class SAEARunResult:
    method: SAEAMethod
    terrain_family: TerrainFamily
    terrain_seed: int
    run_index: int
    run_seed: int
    infill_rule: str
    budget_name: str
    true_candidates_evaluated: int
    true_trials_evaluated: int
    holdout_hypervolume: float
    holdout_hv_gap: float
    holdout_igd_plus: float
    holdout_epsilon: float
    holdout_pareto_regret: float
    holdout_diversity: float
    holdout_nd_count: int
    sim_seconds: float
    train_seconds: float
    total_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "terrain_family": self.terrain_family,
            "terrain_seed": self.terrain_seed,
            "run_index": self.run_index,
            "run_seed": self.run_seed,
            "infill_rule": self.infill_rule,
            "budget_name": self.budget_name,
            "true_candidates_evaluated": self.true_candidates_evaluated,
            "true_trials_evaluated": self.true_trials_evaluated,
            "holdout_hypervolume": self.holdout_hypervolume,
            "holdout_hv_gap": self.holdout_hv_gap,
            "holdout_igd_plus": self.holdout_igd_plus,
            "holdout_epsilon": self.holdout_epsilon,
            "holdout_pareto_regret": self.holdout_pareto_regret,
            "holdout_diversity": self.holdout_diversity,
            "holdout_nd_count": self.holdout_nd_count,
            "sim_seconds": round(self.sim_seconds, 3),
            "train_seconds": round(self.train_seconds, 3),
            "total_seconds": round(self.total_seconds, 3),
        }


def run_single_saea(
    *,
    method: SAEAMethod,
    terrain_family: TerrainFamily,
    terrain_seed: int,
    run_index: int,
    run_seed: int,
    cfg: FrozenExperimentConfig,
    budget: BudgetAllocation,
    infill_rule: Literal["uncertainty_aware", "prediction_only"],
    train_combat_seeds: tuple[int, ...],
    holdout_combat_seeds: tuple[int, ...],
    reference_front: NDArray[np.float64],
    reference_hv: float,
    eval_cache: EvaluationCache,
    max_workers: int = 8,
    nn_epochs: int = 25,
    device: torch.device | None = None,
    pretrained_ensemble: DeepEnsembleSurrogate | None = None,
    finetune_lr: float = 3e-4,
) -> SAEARunResult:
    """Execute one independent SAEA optimization run + 64-seed hold-out re-evaluation."""
    t_start = time.perf_counter()
    sim_sec = 0.0
    train_sec = 0.0

    grid = default_placement_grid(cfg.bounds)
    terrain = generate_terrain_instance(terrain_family, terrain_seed, bounds=cfg.bounds)
    cached_raw = encode_raw_terrain(terrain)
    cached_ana = compute_analytical_value_map(terrain)
    obj1, obj2 = cfg.objectives
    crn_seeds = train_combat_seeds[: budget.combat_seeds_per_candidate]
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device is None
        else device
    )

    # Identical initial DoE per (terrain, run_seed) across all methods for paired CRN (§8.5).
    doe_rng = np.random.default_rng(run_seed * 7919 + terrain_seed * 31 + 11)
    opt_rng = np.random.default_rng(run_seed * 104729 + terrain_seed * 97 + 3)

    archive_placements = sample_feasible_placements(
        grid, budget.initial_doe_candidates, doe_rng, unique=True
    )
    seen_keys = {p.key() for p in archive_placements}

    t_sim = time.perf_counter()
    init_metrics = eval_cache.evaluate_batch(
        terrain_family,
        terrain_seed,
        archive_placements,
        crn_seeds,
        max_workers=max_workers,
    )
    sim_sec += time.perf_counter() - t_sim
    archive_objs = np.array(
        [[m[obj1], m[obj2]] for m in init_metrics], dtype=np.float64
    )

    remaining = budget.candidates_per_run - len(archive_placements)
    iteration = 0

    while remaining > 0:
        iteration += 1
        batch_k = min(budget.batch_size, remaining)

        if method == "random_search":
            next_batch: list[DiscretePlacement] = []
            while len(next_batch) < batch_k:
                cands = sample_feasible_placements(
                    grid, batch_k * 2, opt_rng, unique=True
                )
                for c in cands:
                    if c.key() not in seen_keys:
                        seen_keys.add(c.key())
                        next_batch.append(c)
                        if len(next_batch) == batch_k:
                            break
        elif method == "true_nsga2":
            pop_idx = nsga2_select(archive_objs, min(len(archive_placements), 40))
            pop_p = [archive_placements[i] for i in pop_idx]
            pop_o = archive_objs[pop_idx]
            next_batch = generate_offspring(
                pop_p, pop_o, batch_k, grid, opt_rng, seen_keys=seen_keys
            )
            seen_keys.update(p.key() for p in next_batch)
        else:
            # Build candidate pool via evolutionary variation + random exploration
            pop_idx = nsga2_select(archive_objs, min(len(archive_placements), 40))
            pop_p = [archive_placements[i] for i in pop_idx]
            pop_o = archive_objs[pop_idx]
            evo_pool = generate_offspring(
                pop_p, pop_o, max(batch_k * 8, 80), grid, opt_rng, seen_keys=seen_keys
            )
            pool_keys = seen_keys | {p.key() for p in evo_pool}
            rand_pool: list[DiscretePlacement] = []
            for c in sample_feasible_placements(grid, 60, opt_rng, unique=True):
                if c.key() not in pool_keys:
                    pool_keys.add(c.key())
                    rand_pool.append(c)
                    if len(rand_pool) >= 40:
                        break
            candidate_pool = evo_pool + rand_pool

            t_tr = time.perf_counter()
            if method == "parego_gp":
                beta = 1.0 if infill_rule == "uncertainty_aware" else 0.0
                next_batch = _select_parego_gp_batch(
                    terrain,
                    archive_placements,
                    archive_objs,
                    candidate_pool,
                    batch_k,
                    grid,
                    opt_rng,
                    norm_min=cfg.regret_normalization_min,
                    norm_max=cfg.regret_normalization_max,
                    ucb_beta=beta,
                )
            else:
                tr_raw, tr_pl, tr_ana, tr_agg = build_batch_tensors(
                    terrain,
                    archive_placements,
                    grid,
                    cached_raw=cached_raw,
                    cached_analytical=cached_ana,
                )
                if pretrained_ensemble is not None:
                    ensemble = finetune_deep_ensemble(
                        pretrained_ensemble,
                        raw_terrain=tr_raw,
                        placement_grid=tr_pl,
                        analytical_vmap=tr_ana,
                        agg_features=tr_agg,
                        targets=archive_objs.astype(np.float32),
                        epochs=nn_epochs,
                        batch_size=32,
                        lr=finetune_lr,
                        weight_decay=1e-4,
                        tv_weight=1e-3,
                        seed=run_seed * 100 + iteration,
                    )
                else:
                    ensemble = train_deep_ensemble(
                        cast(ModelKind, method),
                        raw_terrain=tr_raw,
                        placement_grid=tr_pl,
                        analytical_vmap=tr_ana,
                        agg_features=tr_agg,
                        targets=archive_objs.astype(np.float32),
                        ensemble_size=cfg.primary.ensemble_size,
                        k_channels=cfg.primary.bottleneck_channels_k,
                        epochs=nn_epochs,
                        batch_size=32,
                        lr=1e-3,
                        weight_decay=1e-4,
                        tv_weight=1e-3,
                        seed=run_seed * 100 + iteration,
                        device=dev,
                    )
                pl_raw, pl_pl, pl_ana, pl_agg = build_batch_tensors(
                    terrain,
                    candidate_pool,
                    grid,
                    cached_raw=cached_raw,
                    cached_analytical=cached_ana,
                )
                pred_mean, pred_std = ensemble.predict(pl_raw, pl_pl, pl_ana, pl_agg)
                beta = 1.0 if infill_rule == "uncertainty_aware" else 0.0
                acq_objs = pred_mean + beta * pred_std
                chosen_idx = nsga2_select(acq_objs, batch_k)
                next_batch = [candidate_pool[i] for i in chosen_idx]
            train_sec += time.perf_counter() - t_tr
            seen_keys.update(p.key() for p in next_batch)

        if not next_batch:
            break

        t_sim = time.perf_counter()
        batch_metrics = eval_cache.evaluate_batch(
            terrain_family, terrain_seed, next_batch, crn_seeds, max_workers=max_workers
        )
        sim_sec += time.perf_counter() - t_sim
        batch_objs = np.array(
            [[m[obj1], m[obj2]] for m in batch_metrics], dtype=np.float64
        )
        archive_placements.extend(next_batch)
        archive_objs = np.vstack([archive_objs, batch_objs])
        remaining -= len(next_batch)

    # Final candidate set (non-dominated on search CRN, capped at 20) re-evaluated on 64 hold-out seeds (§10).
    nd_search_idx = nsga2_select(
        archive_objs, min(20, int(pareto_front_indices(archive_objs).size))
    )
    final_candidates = [archive_placements[i] for i in nd_search_idx]

    t_sim = time.perf_counter()
    holdout_metrics = eval_cache.evaluate_batch(
        terrain_family,
        terrain_seed,
        final_candidates,
        holdout_combat_seeds,
        max_workers=max_workers,
    )
    sim_sec += time.perf_counter() - t_sim
    holdout_objs = np.array(
        [[m[obj1], m[obj2]] for m in holdout_metrics], dtype=np.float64
    )
    nd_ho_idx = pareto_front_indices(holdout_objs)
    nd_ho_pts = holdout_objs[nd_ho_idx]

    hv = hypervolume_2d(nd_ho_pts, cfg.hypervolume_reference_point)
    hv_gap = max(reference_hv - hv, 0.0)
    lo = np.asarray(cfg.regret_normalization_min, dtype=np.float64)
    hi = np.asarray(cfg.regret_normalization_max, dtype=np.float64)
    span = np.maximum(hi - lo, 1e-12)
    igd = igd_plus((nd_ho_pts - lo) / span, (reference_front - lo) / span)
    eps = additive_epsilon_indicator(
        (nd_ho_pts - lo) / span, (reference_front - lo) / span
    )
    regret = pareto_regret(
        nd_ho_pts,
        reference_front,
        norm_min=cfg.regret_normalization_min,
        norm_max=cfg.regret_normalization_max,
        weights=uniform_2d_weights(cfg.regret_weight_count),
        augmented_rho=cfg.regret_augmented_rho,
    )
    diversity = objective_diversity_spread(
        nd_ho_pts,
        norm_min=cfg.regret_normalization_min,
        norm_max=cfg.regret_normalization_max,
    )

    return SAEARunResult(
        method=method,
        terrain_family=terrain_family,
        terrain_seed=terrain_seed,
        run_index=run_index,
        run_seed=run_seed,
        infill_rule=infill_rule,
        budget_name=budget.name,
        true_candidates_evaluated=len(archive_placements),
        true_trials_evaluated=len(archive_placements) * len(crn_seeds),
        holdout_hypervolume=hv,
        holdout_hv_gap=hv_gap,
        holdout_igd_plus=igd,
        holdout_epsilon=eps,
        holdout_pareto_regret=regret,
        holdout_diversity=diversity,
        holdout_nd_count=int(len(nd_ho_idx)),
        sim_seconds=sim_sec,
        train_seconds=train_sec,
        total_seconds=time.perf_counter() - t_start,
    )
