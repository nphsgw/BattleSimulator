"""Unified SAEA engine for surrogate v2 (methods #1-#9, persistent worker pool + cache)."""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from experiments.surrogate_v1.analytical_value_map import (
    compute_analytical_value_map,
    encode_raw_terrain,
)
from experiments.surrogate_v1.config import BudgetAllocation
from experiments.surrogate_v1.metrics import (
    additive_epsilon_indicator,
    hypervolume_2d,
    igd_plus,
    objective_diversity_spread,
    pareto_front_indices,
    pareto_regret,
    uniform_2d_weights,
)
from experiments.surrogate_v1.saea import ALL_SAEA_METHODS, SAEAMethod
from experiments.surrogate_v1.terrains import (
    TerrainFamily,
    TerrainInstance,
    generate_terrain_instance,
)
from experiments.surrogate_v2.config import FrozenExperimentConfigV2
from experiments.surrogate_v2.features import (
    build_batch_tensors_v2,
    extract_aggregate_features_v2,
)
from experiments.surrogate_v2.metrics import aggregate_candidate_objectives_v2
from experiments.surrogate_v2.models_torch import (
    ModelKind,
    train_deep_ensemble_v2,
)
from experiments.surrogate_v2.nsga2 import generate_offspring_v2, nsga2_select
from experiments.surrogate_v2.placement_grid import (
    PlacementGridV2,
    Team0Placement,
    default_placement_grid_v2,
    sample_feasible_team0_placements,
    select_dual_enemy_formations,
)
from experiments.surrogate_v2.runner import EvaluationTaskV2, _worker_chunk_v2


class EvaluationCacheV2:
    """Persistent worker-pool + deterministic cache for v2 dual-formation evaluations."""

    def __init__(
        self,
        cfg: FrozenExperimentConfigV2,
        *,
        max_workers: int = 8,
    ) -> None:
        self.cfg = cfg
        self.max_workers = max_workers
        self._executor: ProcessPoolExecutor | None = (
            ProcessPoolExecutor(max_workers=max_workers) if max_workers > 1 else None
        )
        self._cache: dict[
            tuple[str, int, tuple[int, int, int], tuple[int, ...], tuple[int, ...]],
            tuple[float, float],
        ] = {}

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def __enter__(self) -> EvaluationCacheV2:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _run_tasks(self, tasks: list[EvaluationTaskV2]) -> list[Any]:
        if not tasks:
            return []
        chunk_size = max(12, len(tasks) // max(self.max_workers * 2, 1))
        chunks = [tasks[i : i + chunk_size] for i in range(0, len(tasks), chunk_size)]
        if self._executor is None or len(chunks) == 1:
            out: list[Any] = []
            for ch in chunks:
                out.extend(_worker_chunk_v2(ch))
            return out
        out = []
        for ch_res in self._executor.map(_worker_chunk_v2, chunks):
            out.extend(ch_res)
        return out

    def evaluate_dual_batch(
        self,
        family: TerrainFamily,
        terrain_seed: int,
        placements: list[Team0Placement],
        seeds_north: tuple[int, ...],
        seeds_south: tuple[int, ...],
    ) -> NDArray[np.float64]:
        missing: list[Team0Placement] = []
        missing_keys: set[tuple[int, int, int]] = set()
        for p in placements:
            ckey = (family, terrain_seed, p.key(), seeds_north, seeds_south)
            if ckey not in self._cache and p.key() not in missing_keys:
                missing.append(p)
                missing_keys.add(p.key())

        if missing:
            kn = len(seeds_north)
            ks = len(seeds_south)
            tasks_n = [
                EvaluationTaskV2(
                    family,
                    terrain_seed,
                    p,
                    s,
                    enemy_formation="north",
                    max_ticks=self.cfg.max_ticks,
                    stalemate_ticks=self.cfg.stalemate_ticks,
                )
                for p in missing
                for s in seeds_north
            ]
            tasks_s = [
                EvaluationTaskV2(
                    family,
                    terrain_seed,
                    p,
                    s,
                    enemy_formation="south",
                    max_ticks=self.cfg.max_ticks,
                    stalemate_ticks=self.cfg.stalemate_ticks,
                )
                for p in missing
                for s in seeds_south
            ]
            all_res = self._run_tasks(tasks_n + tasks_s)
            res_n = all_res[: len(tasks_n)]
            res_s = all_res[len(tasks_n) :]
            for i, p in enumerate(missing):
                agg_n = aggregate_candidate_objectives_v2(
                    res_n[i * kn : (i + 1) * kn], max_ticks=self.cfg.max_ticks
                )
                agg_s = aggregate_candidate_objectives_v2(
                    res_s[i * ks : (i + 1) * ks], max_ticks=self.cfg.max_ticks
                )
                self._cache[
                    (family, terrain_seed, p.key(), seeds_north, seeds_south)
                ] = (
                    agg_n["net_durability_margin"],
                    agg_s["net_durability_margin"],
                )

        return np.array(
            [
                self._cache[(family, terrain_seed, p.key(), seeds_north, seeds_south)]
                for p in placements
            ],
            dtype=np.float64,
        )


def _select_parego_gp_batch_v2(
    terrain: TerrainInstance,
    north_t1: tuple[int, int, int],
    south_t1: tuple[int, int, int],
    archive_placements: list[Team0Placement],
    archive_objs: NDArray[np.float64],
    candidate_pool: list[Team0Placement],
    batch_size: int,
    grid: PlacementGridV2,
    rng: np.random.Generator,
    *,
    norm_min: tuple[float, float],
    norm_max: tuple[float, float],
    ucb_beta: float = 1.0,
) -> list[Team0Placement]:
    lo = np.asarray(norm_min, dtype=np.float64)
    hi = np.asarray(norm_max, dtype=np.float64)
    span = np.maximum(hi - lo, 1e-12)

    X_train = np.stack(
        [
            extract_aggregate_features_v2(terrain, p, north_t1, south_t1, grid)
            for p in archive_placements
        ],
        axis=0,
    ).astype(np.float64)
    X_pool = np.stack(
        [
            extract_aggregate_features_v2(terrain, p, north_t1, south_t1, grid)
            for p in candidate_pool
        ],
        axis=0,
    ).astype(np.float64)
    mean_x = np.mean(X_train, axis=0, keepdims=True)
    raw_std_x = np.std(X_train, axis=0, keepdims=True)
    std_x = np.where(raw_std_x < 1e-6, 1.0, raw_std_x)
    X_tr_n = (X_train - mean_x) / std_x
    X_pl_n = (X_pool - mean_x) / std_x

    w0 = float(rng.uniform(0.0, 1.0))
    w = np.array([w0, 1.0 - w0], dtype=np.float64)
    y_norm = (archive_objs - lo) / span
    gap = np.maximum(1.0 - y_norm, 0.0)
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
class SAEARunResultV2:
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


def run_single_saea_v2(
    *,
    method: SAEAMethod,
    terrain_family: TerrainFamily,
    terrain_seed: int,
    run_index: int,
    run_seed: int,
    cfg: FrozenExperimentConfigV2,
    budget: BudgetAllocation,
    infill_rule: Literal["uncertainty_aware", "prediction_only"],
    train_combat_seeds: tuple[int, ...],
    holdout_seeds_north: tuple[int, ...],
    holdout_seeds_south: tuple[int, ...],
    reference_front: NDArray[np.float64],
    reference_hv: float,
    eval_cache: EvaluationCacheV2,
    nn_epochs: int = 25,
    device: torch.device | None = None,
) -> SAEARunResultV2:
    """Execute one independent v2 SAEA run + 64-seed hold-out re-evaluation."""
    t_start = time.perf_counter()
    sim_sec = 0.0
    train_sec = 0.0

    grid = default_placement_grid_v2(cfg.bounds)
    terrain = generate_terrain_instance(terrain_family, terrain_seed, bounds=cfg.bounds)
    north_t1, south_t1 = select_dual_enemy_formations(terrain, grid)
    cached_raw = encode_raw_terrain(terrain)
    cached_ana = compute_analytical_value_map(terrain)

    k_per_form = max(1, budget.combat_seeds_per_candidate // 2)
    crn_seeds = train_combat_seeds[:k_per_form]
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device is None
        else device
    )

    doe_rng = np.random.default_rng(run_seed * 7919 + terrain_seed * 31 + 11)
    opt_rng = np.random.default_rng(run_seed * 104729 + terrain_seed * 97 + 3)

    archive_placements = sample_feasible_team0_placements(
        grid, budget.initial_doe_candidates, doe_rng, unique=True
    )
    seen_keys = {p.key() for p in archive_placements}

    t_sim = time.perf_counter()
    archive_objs = eval_cache.evaluate_dual_batch(
        terrain_family, terrain_seed, archive_placements, crn_seeds, crn_seeds
    )
    sim_sec += time.perf_counter() - t_sim

    remaining = budget.candidates_per_run - len(archive_placements)
    iteration = 0

    while remaining > 0:
        iteration += 1
        batch_k = min(budget.batch_size, remaining)

        if method == "random_search":
            next_batch: list[Team0Placement] = []
            while len(next_batch) < batch_k:
                cands = sample_feasible_team0_placements(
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
            next_batch = generate_offspring_v2(
                pop_p, pop_o, batch_k, grid, opt_rng, seen_keys=seen_keys
            )
            seen_keys.update(p.key() for p in next_batch)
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

            t_tr = time.perf_counter()
            if method == "parego_gp":
                beta = 1.0 if infill_rule == "uncertainty_aware" else 0.0
                next_batch = _select_parego_gp_batch_v2(
                    terrain,
                    north_t1,
                    south_t1,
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
                tr_raw, tr_pl, tr_ana, tr_agg = build_batch_tensors_v2(
                    terrain,
                    archive_placements,
                    grid,
                    north_t1=north_t1,
                    south_t1=south_t1,
                    cached_raw=cached_raw,
                    cached_analytical=cached_ana,
                )
                ensemble = train_deep_ensemble_v2(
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
                pl_raw, pl_pl, pl_ana, pl_agg = build_batch_tensors_v2(
                    terrain,
                    candidate_pool,
                    grid,
                    north_t1=north_t1,
                    south_t1=south_t1,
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
        batch_objs = eval_cache.evaluate_dual_batch(
            terrain_family, terrain_seed, next_batch, crn_seeds, crn_seeds
        )
        sim_sec += time.perf_counter() - t_sim
        archive_placements.extend(next_batch)
        archive_objs = np.vstack([archive_objs, batch_objs])
        remaining -= len(next_batch)

    nd_search_idx = nsga2_select(
        archive_objs, min(20, int(pareto_front_indices(archive_objs).size))
    )
    final_candidates = [archive_placements[i] for i in nd_search_idx]

    t_sim = time.perf_counter()
    holdout_objs = eval_cache.evaluate_dual_batch(
        terrain_family,
        terrain_seed,
        final_candidates,
        holdout_seeds_north,
        holdout_seeds_south,
    )
    sim_sec += time.perf_counter() - t_sim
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

    return SAEARunResultV2(
        method=method,
        terrain_family=terrain_family,
        terrain_seed=terrain_seed,
        run_index=run_index,
        run_seed=run_seed,
        infill_rule=infill_rule,
        budget_name=budget.name,
        true_candidates_evaluated=len(archive_placements),
        true_trials_evaluated=len(archive_placements) * len(crn_seeds) * 2,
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


__all__ = [
    "ALL_SAEA_METHODS",
    "EvaluationCacheV2",
    "SAEAMethod",
    "SAEARunResultV2",
    "run_single_saea_v2",
]
