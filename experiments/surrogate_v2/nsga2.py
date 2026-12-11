"""NSGA-II operators for surrogate v2 Team0Placement (3-unit discrete grid)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from experiments.surrogate_v1.nsga2 import (
    crowding_distance,
    fast_non_dominated_sort,
    nsga2_select,
)
from experiments.surrogate_v2.placement_grid import (
    PlacementGridV2,
    Team0Placement,
    repair_team0_placement,
)


def _tournament_pick(
    ranks: NDArray[np.intp],
    crowding: NDArray[np.float64],
    rng: np.random.Generator,
) -> int:
    n = ranks.shape[0]
    i, j = int(rng.integers(0, n)), int(rng.integers(0, n))
    if ranks[i] < ranks[j]:
        return i
    if ranks[j] < ranks[i]:
        return j
    return i if crowding[i] >= crowding[j] else j


def generate_offspring_v2(
    parents: Sequence[Team0Placement],
    objectives: NDArray[np.float64],
    offspring_count: int,
    grid: PlacementGridV2,
    rng: np.random.Generator,
    *,
    crossover_prob: float = 0.8,
    mutation_prob: float = 0.35,
    seen_keys: set[tuple[int, int, int]] | None = None,
) -> list[Team0Placement]:
    """Generate feasible 3-unit Team 0 offspring via tournament, crossover, and mutation."""
    n = len(parents)
    if n < 2:
        raise ValueError("parents must contain at least 2 placements")
    fronts = fast_non_dominated_sort(objectives)
    ranks = np.empty(n, dtype=np.intp)
    crowding = np.zeros(n, dtype=np.float64)
    for rank, front in enumerate(fronts):
        for idx in front:
            ranks[idx] = rank
        cd = crowding_distance(objectives, front)
        for idx, val in zip(front, cd, strict=True):
            crowding[idx] = val

    children: list[Team0Placement] = []
    local_seen = set() if seen_keys is None else set(seen_keys)
    max_attempts = offspring_count * 25
    attempts = 0
    while len(children) < offspring_count and attempts < max_attempts:
        attempts += 1
        p1 = parents[_tournament_pick(ranks, crowding, rng)]
        p2 = parents[_tournament_pick(ranks, crowding, rng)]
        raw = list(p1.indices)
        if rng.random() < crossover_prob:
            for k in range(3):
                if rng.random() < 0.5:
                    raw[k] = p2.indices[k]
        for k in range(3):
            if rng.random() < mutation_prob:
                if rng.random() < 0.5:
                    r, c = divmod(raw[k], 6)
                    dr = int(rng.choice([-1, 0, 1]))
                    dc = int(rng.choice([-1, 0, 1]))
                    nr = int(np.clip(r + dr, 0, 5))
                    nc = int(np.clip(c + dc, 0, 5))
                    raw[k] = nr * 6 + nc
                else:
                    raw[k] = int(rng.integers(0, grid.team0_count))
        child = repair_team0_placement((raw[0], raw[1], raw[2]), grid)
        if seen_keys is not None and child.key() in local_seen:
            continue
        local_seen.add(child.key())
        children.append(child)
    return children


__all__ = [
    "crowding_distance",
    "fast_non_dominated_sort",
    "generate_offspring_v2",
    "nsga2_select",
]
