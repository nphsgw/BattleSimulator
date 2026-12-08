"""Discrete placement grid, feasibility checks, and repair operators (§4.1, §12.2)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Self

import numpy as np
from pydantic import BaseModel, ConfigDict, FiniteFloat, StrictInt, model_validator

import battlesim as bsm
from experiments.surrogate_v1.config import (
    DEFAULT_UNITS_2V2,
    ExperimentBounds,
    UnitRoleSpec,
)


class PlacementGrid(BaseModel):
    """Team-partitioned discrete placement cells inside scenario bounds."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    bounds: ExperimentBounds = ExperimentBounds()
    team0_cells: tuple[tuple[FiniteFloat, FiniteFloat], ...]
    team1_cells: tuple[tuple[FiniteFloat, FiniteFloat], ...]
    min_unit_separation: FiniteFloat = 0.7

    @model_validator(mode="after")
    def _validate_grid(self) -> Self:
        if len(self.team0_cells) < 2 or len(self.team1_cells) < 2:
            raise ValueError("each team must have at least 2 placement cells")
        if self.min_unit_separation <= 0:
            raise ValueError("min_unit_separation must be positive")
        xmin, xmax, ymin, ymax = self.bounds.as_tuple()
        all_cells = (*self.team0_cells, *self.team1_cells)
        if len(set(all_cells)) != len(all_cells):
            raise ValueError("placement cells must be unique across both teams")
        for x, y in all_cells:
            if not (xmin <= x <= xmax and ymin <= y <= ymax):
                raise ValueError(f"cell {(x, y)} lies outside scenario bounds")
        return self

    @property
    def team0_count(self) -> int:
        return len(self.team0_cells)

    @property
    def team1_count(self) -> int:
        return len(self.team1_cells)

    @property
    def search_space_size(self) -> int:
        """Ordered distinct pairs per team (2 distinct roles per team)."""
        n0 = len(self.team0_cells)
        n1 = len(self.team1_cells)
        return (n0 * (n0 - 1)) * (n1 * (n1 - 1))


@dataclass(frozen=True)
class DiscretePlacement:
    """Discrete 2v2 placement encoded as cell indices per unit role.

    team0_indices = (vanguard_cell, marksman_cell)
    team1_indices = (vanguard_cell, marksman_cell)
    """

    team0_indices: tuple[int, int]
    team1_indices: tuple[int, int]

    def validate(self, grid: PlacementGrid) -> None:
        n0 = grid.team0_count
        n1 = grid.team1_count
        for idx in self.team0_indices:
            if type(idx) is not int or not (0 <= idx < n0):
                raise ValueError(f"team0 cell index {idx} out of range [0, {n0})")
        for idx in self.team1_indices:
            if type(idx) is not int or not (0 <= idx < n1):
                raise ValueError(f"team1 cell index {idx} out of range [0, {n1})")
        if self.team0_indices[0] == self.team0_indices[1]:
            raise ValueError("team0 units cannot occupy the same cell")
        if self.team1_indices[0] == self.team1_indices[1]:
            raise ValueError("team1 units cannot occupy the same cell")
        coords = (
            grid.team0_cells[self.team0_indices[0]],
            grid.team0_cells[self.team0_indices[1]],
            grid.team1_cells[self.team1_indices[0]],
            grid.team1_cells[self.team1_indices[1]],
        )
        for i in range(len(coords)):
            for j in range(i + 1, len(coords)):
                dist = math.hypot(
                    coords[i][0] - coords[j][0], coords[i][1] - coords[j][1]
                )
                if dist < grid.min_unit_separation:
                    raise ValueError(
                        f"units {i} and {j} violate min_unit_separation "
                        f"({dist:.3f} < {grid.min_unit_separation})"
                    )

    def key(self) -> tuple[int, int, int, int]:
        return (
            self.team0_indices[0],
            self.team0_indices[1],
            self.team1_indices[0],
            self.team1_indices[1],
        )

    def to_armies(
        self,
        grid: PlacementGrid,
        units: tuple[UnitRoleSpec, ...] = DEFAULT_UNITS_2V2,
    ) -> tuple[bsm.ArmySpec, ...]:
        self.validate(grid)
        team0_roles = [u for u in units if u.team_id == 0]
        team1_roles = [u for u in units if u.team_id == 1]
        if len(team0_roles) != 2 or len(team1_roles) != 2:
            raise ValueError("2v2 grid requires exactly 2 roles per team")
        specs: list[bsm.ArmySpec] = []
        for role, cell_idx in zip(team0_roles, self.team0_indices, strict=True):
            specs.append(
                bsm.ArmySpec(
                    name=role.name,
                    count=1,
                    initial_positions=(grid.team0_cells[cell_idx],),
                    init_ai=role.init_ai,
                    rolling_ai=role.rolling_ai,
                    decision_ai=role.decision_ai,
                )
            )
        for role, cell_idx in zip(team1_roles, self.team1_indices, strict=True):
            specs.append(
                bsm.ArmySpec(
                    name=role.name,
                    count=1,
                    initial_positions=(grid.team1_cells[cell_idx],),
                    init_ai=role.init_ai,
                    rolling_ai=role.rolling_ai,
                    decision_ai=role.decision_ai,
                )
            )
        return tuple(specs)


def default_placement_grid(
    bounds: ExperimentBounds | None = None,
) -> PlacementGrid:
    """5x5 = 25 discrete cells per side (team0 left x in [1, 4], team1 right x in [6, 9])."""
    selected_bounds = ExperimentBounds() if bounds is None else bounds
    xs_left = (1.0, 1.75, 2.5, 3.25, 4.0)
    xs_right = (6.0, 6.75, 7.5, 8.25, 9.0)
    ys = (1.5, 3.25, 5.0, 6.75, 8.5)
    team0 = tuple((x, y) for x in xs_left for y in ys)
    team1 = tuple((x, y) for x in xs_right for y in ys)
    return PlacementGrid(
        bounds=selected_bounds,
        team0_cells=team0,
        team1_cells=team1,
        min_unit_separation=0.7,
    )


def repair_placement(
    raw_indices: tuple[int, int, int, int],
    grid: PlacementGrid,
) -> DiscretePlacement:
    """Deterministic feasibility repair shared by all optimizers (§4.1)."""
    a0 = int(raw_indices[0]) % grid.team0_count
    a1 = int(raw_indices[1]) % grid.team0_count
    if a1 == a0:
        a1 = (a0 + 1) % grid.team0_count

    b0 = int(raw_indices[2]) % grid.team1_count
    b1 = int(raw_indices[3]) % grid.team1_count
    if b1 == b0:
        b1 = (b0 + 1) % grid.team1_count

    repaired = DiscretePlacement((a0, a1), (b0, b1))
    repaired.validate(grid)
    return repaired


def sample_feasible_placements(
    grid: PlacementGrid,
    count: int,
    rng: np.random.Generator,
    *,
    unique: bool = True,
    fixed_team1: tuple[int, int] | None = None,
) -> list[DiscretePlacement]:
    """Draw feasible 2v2 placements using an explicit Generator."""
    if count < 1:
        raise ValueError("count must be at least 1")
    results: list[DiscretePlacement] = []
    seen: set[tuple[int, int, int, int]] = set()
    max_attempts = count * 50
    attempts = 0
    while len(results) < count:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError("unable to sample requested number of unique placements")
        t0 = rng.choice(grid.team0_count, size=2, replace=False)
        if fixed_team1 is not None:
            t1 = (int(fixed_team1[0]), int(fixed_team1[1]))
        else:
            t1_arr = rng.choice(grid.team1_count, size=2, replace=False)
            t1 = (int(t1_arr[0]), int(t1_arr[1]))
        candidate = DiscretePlacement((int(t0[0]), int(t0[1])), t1)
        try:
            candidate.validate(grid)
        except ValueError:
            continue
        if unique and candidate.key() in seen:
            continue
        seen.add(candidate.key())
        results.append(candidate)
    return results


def placement_to_grid_tensor(
    placement: DiscretePlacement,
    grid: PlacementGrid,
    shape: tuple[int, int],
) -> np.ndarray:
    """Encode unit positions as 4-channel binary spatial grid (a_van, a_mrk, b_van, b_mrk)."""
    xmin, xmax, ymin, ymax = grid.bounds.as_tuple()
    tensor = np.zeros((4, shape[0], shape[1]), dtype=np.float32)
    coords = (
        grid.team0_cells[placement.team0_indices[0]],
        grid.team0_cells[placement.team0_indices[1]],
        grid.team1_cells[placement.team1_indices[0]],
        grid.team1_cells[placement.team1_indices[1]],
    )
    for ch, (x, y) in enumerate(coords):
        xi = int(
            np.clip(np.interp(x, (xmin, xmax), (0, shape[0] - 1)), 0, shape[0] - 1)
        )
        yi = int(
            np.clip(np.interp(y, (ymin, ymax), (0, shape[1] - 1)), 0, shape[1] - 1)
        )
        tensor[ch, xi, yi] = 1.0
    return tensor


# Type check helper alias export
CellIndex = StrictInt
