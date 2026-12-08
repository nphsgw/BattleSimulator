"""Discrete NSGA-II primitives shared by reference front approximation and SAEA."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from experiments.surrogate_v1.placement_grid import (
    DiscretePlacement,
    PlacementGrid,
    repair_placement,
)


def fast_non_dominated_sort(objectives: NDArray[np.float64]) -> list[list[int]]:
    """Deb et al. fast non-dominated sorting (all objectives maximized)."""
    pts = np.asarray(objectives, dtype=np.float64)
    n = pts.shape[0]
    if n == 0:
        return []
    dominates: list[list[int]] = [[] for _ in range(n)]
    domination_count = np.zeros(n, dtype=np.int64)
    first_front: list[int] = []

    for p in range(n):
        ge = np.all(pts[p] >= pts, axis=1)
        gt = np.any(pts[p] > pts, axis=1)
        dom_by_p = np.flatnonzero(ge & gt)
        dominates[p] = [int(q) for q in dom_by_p]

        le = np.all(pts >= pts[p], axis=1)
        lt = np.any(pts > pts[p], axis=1)
        count = int(np.sum(le & lt))
        domination_count[p] = count
        if count == 0:
            first_front.append(p)

    fronts: list[list[int]] = []
    current = first_front
    while current:
        fronts.append(current)
        next_front: list[int] = []
        for p in current:
            for q in dominates[p]:
                domination_count[q] -= 1
                if domination_count[q] == 0:
                    next_front.append(q)
        current = next_front
    return fronts


def crowding_distance(
    objectives: NDArray[np.float64],
    front: list[int],
) -> NDArray[np.float64]:
    """Crowding distance for indices in one Pareto front."""
    k = len(front)
    if k == 0:
        return np.array([], dtype=np.float64)
    if k <= 2:
        return np.full(k, np.inf, dtype=np.float64)
    pts = np.asarray(objectives, dtype=np.float64)[front]
    distances = np.zeros(k, dtype=np.float64)
    n_obj = pts.shape[1]
    for m in range(n_obj):
        order = np.argsort(pts[:, m], kind="mergesort")
        distances[order[0]] = np.inf
        distances[order[-1]] = np.inf
        span = float(pts[order[-1], m] - pts[order[0], m])
        if span <= 1e-12:
            continue
        for pos in range(1, k - 1):
            distances[order[pos]] += (
                float(pts[order[pos + 1], m] - pts[order[pos - 1], m]) / span
            )
    return distances


def nsga2_select(
    objectives: NDArray[np.float64],
    k: int,
) -> list[int]:
    """Select top-k indices by Pareto rank then descending crowding distance."""
    if k <= 0 or objectives.shape[0] == 0:
        return []
    fronts = fast_non_dominated_sort(objectives)
    selected: list[int] = []
    for front in fronts:
        if len(selected) + len(front) <= k:
            selected.extend(front)
        else:
            remaining = k - len(selected)
            dist = crowding_distance(objectives, front)
            order = np.argsort(-dist, kind="mergesort")
            selected.extend(front[int(i)] for i in order[:remaining])
            break
    return selected


def crossover_and_mutate(
    parent_a: DiscretePlacement,
    parent_b: DiscretePlacement,
    grid: PlacementGrid,
    rng: np.random.Generator,
    *,
    mutation_rate: float = 0.25,
) -> DiscretePlacement:
    """Uniform crossover + discrete cell mutation followed by deterministic repair."""
    ka = parent_a.key()
    kb = parent_b.key()
    child = [ka[i] if float(rng.random()) < 0.5 else kb[i] for i in range(4)]
    bounds = (grid.team0_count, grid.team0_count, grid.team1_count, grid.team1_count)
    for i in range(4):
        if float(rng.random()) < mutation_rate:
            child[i] = int(rng.integers(0, bounds[i]))
    return repair_placement((child[0], child[1], child[2], child[3]), grid)


def generate_offspring(
    parents: list[DiscretePlacement],
    parent_objectives: NDArray[np.float64],
    offspring_count: int,
    grid: PlacementGrid,
    rng: np.random.Generator,
    *,
    seen_keys: set[tuple[int, int, int, int]] | None = None,
    mutation_rate: float = 0.25,
) -> list[DiscretePlacement]:
    """Binary tournament selection + variation producing unique feasible offspring."""
    if not parents or offspring_count < 1:
        return []
    fronts = fast_non_dominated_sort(parent_objectives)
    ranks = np.empty(len(parents), dtype=np.int64)
    crowd = np.zeros(len(parents), dtype=np.float64)
    for r, front in enumerate(fronts):
        dist = crowding_distance(parent_objectives, front)
        for pos, idx in enumerate(front):
            ranks[idx] = r
            crowd[idx] = dist[pos]

    def _tournament() -> int:
        i = int(rng.integers(0, len(parents)))
        j = int(rng.integers(0, len(parents)))
        if ranks[i] < ranks[j]:
            return i
        if ranks[j] < ranks[i]:
            return j
        return i if crowd[i] >= crowd[j] else j

    local_seen = set() if seen_keys is None else set(seen_keys)
    offspring: list[DiscretePlacement] = []
    attempts = 0
    max_attempts = offspring_count * 40
    while len(offspring) < offspring_count and attempts < max_attempts:
        attempts += 1
        pa = parents[_tournament()]
        pb = parents[_tournament()]
        child = crossover_and_mutate(pa, pb, grid, rng, mutation_rate=mutation_rate)
        key = child.key()
        if key in local_seen:
            continue
        local_seen.add(key)
        offspring.append(child)
    return offspring
