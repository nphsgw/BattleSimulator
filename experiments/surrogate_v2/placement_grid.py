"""3v3 team-0 discrete placement grid and terrain-adaptive fixed enemy defense."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Self

import numpy as np
from pydantic import BaseModel, ConfigDict, FiniteFloat, model_validator

import battlesim as bsm
from experiments.surrogate_v1.config import ExperimentBounds, UnitRoleSpec
from experiments.surrogate_v1.terrains import TerrainInstance
from experiments.surrogate_v2.config import DEFAULT_UNITS_3V3


class PlacementGridV2(BaseModel):
    """6x6 = 36 cells per side; only Team 0 cells are optimization variables."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    bounds: ExperimentBounds = ExperimentBounds()
    team0_cells: tuple[tuple[FiniteFloat, FiniteFloat], ...]
    team1_cells: tuple[tuple[FiniteFloat, FiniteFloat], ...]
    min_unit_separation: FiniteFloat = 0.65

    @model_validator(mode="after")
    def _validate_grid(self) -> Self:
        if len(self.team0_cells) < 3 or len(self.team1_cells) < 3:
            raise ValueError("each team must have at least 3 placement cells")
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
        """Ordered distinct triples for Team 0 (3 distinct roles)."""
        n0 = len(self.team0_cells)
        return n0 * (n0 - 1) * (n0 - 2)


@dataclass(frozen=True)
class Team0Placement:
    """Discrete 3-unit Team 0 placement: (vanguard, marksman, flanker)."""

    indices: tuple[int, int, int]

    def validate(self, grid: PlacementGridV2) -> None:
        n0 = grid.team0_count
        for idx in self.indices:
            if type(idx) is not int or not (0 <= idx < n0):
                raise ValueError(f"team0 cell index {idx} out of range [0, {n0})")
        if len(set(self.indices)) != 3:
            raise ValueError("team0 units cannot occupy the same cell")
        coords = tuple(grid.team0_cells[i] for i in self.indices)
        for i in range(3):
            for j in range(i + 1, 3):
                dist = math.hypot(
                    coords[i][0] - coords[j][0], coords[i][1] - coords[j][1]
                )
                if dist < grid.min_unit_separation:
                    raise ValueError(
                        f"team0 units {i} and {j} violate min_unit_separation "
                        f"({dist:.3f} < {grid.min_unit_separation})"
                    )

    def key(self) -> tuple[int, int, int]:
        return self.indices

    def to_armies(
        self,
        grid: PlacementGridV2,
        team1_indices: tuple[int, int, int],
        units: tuple[UnitRoleSpec, ...] = DEFAULT_UNITS_3V3,
    ) -> tuple[bsm.ArmySpec, ...]:
        self.validate(grid)
        n1 = grid.team1_count
        for idx in team1_indices:
            if type(idx) is not int or not (0 <= idx < n1):
                raise ValueError(f"team1 cell index {idx} out of range [0, {n1})")
        if len(set(team1_indices)) != 3:
            raise ValueError("team1 units cannot occupy the same cell")

        team0_roles = [u for u in units if u.team_id == 0]
        team1_roles = [u for u in units if u.team_id == 1]
        if len(team0_roles) != 3 or len(team1_roles) != 3:
            raise ValueError("3v3 grid requires exactly 3 roles per team")

        specs: list[bsm.ArmySpec] = []
        for role, cell_idx in zip(team0_roles, self.indices, strict=True):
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
        for role, cell_idx in zip(team1_roles, team1_indices, strict=True):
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


def default_placement_grid_v2(
    bounds: ExperimentBounds | None = None,
) -> PlacementGridV2:
    """6x6 = 36 discrete cells per side (spacing >= 0.64 on x, 1.6 on y)."""
    selected_bounds = ExperimentBounds() if bounds is None else bounds
    xs_left = (0.8, 1.44, 2.08, 2.72, 3.36, 4.0)
    xs_right = (6.0, 6.64, 7.28, 7.92, 8.56, 9.2)
    ys = (1.0, 2.6, 4.2, 5.8, 7.4, 9.0)
    team0 = tuple((x, y) for x in xs_left for y in ys)
    team1 = tuple((x, y) for x in xs_right for y in ys)
    return PlacementGridV2(
        bounds=selected_bounds,
        team0_cells=team0,
        team1_cells=team1,
        min_unit_separation=0.60,
    )


def _sample_height(terrain: TerrainInstance, x: float, y: float) -> float:
    xmin, xmax, ymin, ymax = terrain.spec.bounds.as_tuple()
    z = terrain.height_map
    xi = int(
        np.clip(np.interp(x, (xmin, xmax), (0, z.shape[0] - 1)), 0, z.shape[0] - 1)
    )
    yi = int(
        np.clip(np.interp(y, (ymin, ymax), (0, z.shape[1] - 1)), 0, z.shape[1] - 1)
    )
    return float(z[xi, yi])


def _in_cover(terrain: TerrainInstance, x: float, y: float) -> float:
    return (
        1.0
        if any(math.hypot(x - c.x, y - c.y) <= c.radius for c in terrain.covers)
        else 0.0
    )


def select_fixed_team1_indices(
    terrain: TerrainInstance,
    grid: PlacementGridV2,
) -> tuple[int, int, int]:
    """Deterministic terrain-adaptive defensive layout for Team 1: (vanguard, marksman, flanker)."""
    cells = grid.team1_cells
    n = len(cells)

    # 1. Marksman: highest vantage + cover bonus.
    marksman_idx = max(
        range(n),
        key=lambda i: (
            _sample_height(terrain, cells[i][0], cells[i][1])
            + 0.5 * _in_cover(terrain, cells[i][0], cells[i][1]),
            -i,
        ),
    )

    # 2. Vanguard: forward-most cell close to objective (or center (5, 5)).
    if terrain.objectives:
        anchor_x = float(np.mean([o.x for o in terrain.objectives]))
        anchor_y = float(np.mean([o.y for o in terrain.objectives]))
    else:
        anchor_x, anchor_y = 5.0, 5.0

    remaining = [i for i in range(n) if i != marksman_idx]
    vanguard_idx = min(
        remaining,
        key=lambda i: (
            cells[i][0]
            + 0.4 * math.hypot(cells[i][0] - anchor_x, cells[i][1] - anchor_y),
            i,
        ),
    )

    # 3. Flanker: cover + flank position (|y - 5.0|) near mid-depth x=7.5.
    remaining2 = [i for i in remaining if i != vanguard_idx]
    flanker_idx = max(
        remaining2,
        key=lambda i: (
            0.5 * _in_cover(terrain, cells[i][0], cells[i][1])
            + 0.15 * abs(cells[i][1] - 5.0)
            - 0.1 * abs(cells[i][0] - 7.5),
            -i,
        ),
    )
    return (vanguard_idx, marksman_idx, flanker_idx)


def select_dual_enemy_formations(
    terrain: TerrainInstance,
    grid: PlacementGridV2,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Deterministic north (Pattern A) and south (Pattern B) defensive layouts for Team 1."""
    cells = grid.team1_cells
    n = len(cells)

    def _pick(y_sign: float) -> tuple[int, int, int]:
        side = [i for i in range(n) if (cells[i][1] - 5.0) * y_sign > 0.0]
        marksman_idx = max(
            side,
            key=lambda i: (
                _sample_height(terrain, cells[i][0], cells[i][1])
                + 0.5 * _in_cover(terrain, cells[i][0], cells[i][1]),
                -i,
            ),
        )
        rem = [i for i in side if i != marksman_idx]
        vanguard_idx = min(
            rem,
            key=lambda i: (
                cells[i][0] + 0.3 * abs(cells[i][1] - (5.0 + 2.0 * y_sign)),
                i,
            ),
        )
        rem2 = [i for i in rem if i != vanguard_idx]
        flanker_idx = max(
            rem2,
            key=lambda i: (
                0.5 * _in_cover(terrain, cells[i][0], cells[i][1])
                + 0.2 * (cells[i][1] - 5.0) * y_sign
                - 0.1 * abs(cells[i][0] - 7.0),
                -i,
            ),
        )
        return (vanguard_idx, marksman_idx, flanker_idx)

    return _pick(+1.0), _pick(-1.0)


def repair_team0_placement(
    raw_indices: tuple[int, int, int],
    grid: PlacementGridV2,
) -> Team0Placement:
    """Deterministic feasibility repair shared by all optimizers."""
    n0 = grid.team0_count
    chosen: list[int] = []
    for raw in raw_indices:
        candidate = int(raw) % n0
        while candidate in chosen:
            candidate = (candidate + 1) % n0
        chosen.append(candidate)
    repaired = Team0Placement((chosen[0], chosen[1], chosen[2]))
    repaired.validate(grid)
    return repaired


def sample_feasible_team0_placements(
    grid: PlacementGridV2,
    count: int,
    rng: np.random.Generator,
    *,
    unique: bool = True,
) -> list[Team0Placement]:
    """Draw feasible 3-unit Team 0 placements using an explicit Generator."""
    if count < 1:
        raise ValueError("count must be at least 1")
    results: list[Team0Placement] = []
    seen: set[tuple[int, int, int]] = set()
    max_attempts = count * 50
    attempts = 0
    while len(results) < count:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError("unable to sample requested number of unique placements")
        picked = rng.choice(grid.team0_count, size=3, replace=False)
        candidate = Team0Placement((int(picked[0]), int(picked[1]), int(picked[2])))
        try:
            candidate.validate(grid)
        except ValueError:
            continue
        if unique and candidate.key() in seen:
            continue
        seen.add(candidate.key())
        results.append(candidate)
    return results


def placement_v2_to_grid_tensor(
    placement: Team0Placement,
    team1_indices: tuple[int, int, int],
    grid: PlacementGridV2,
    shape: tuple[int, int],
) -> np.ndarray:
    """Encode 3v3 unit positions as 6-channel binary spatial grid."""
    xmin, xmax, ymin, ymax = grid.bounds.as_tuple()
    tensor = np.zeros((6, shape[0], shape[1]), dtype=np.float32)
    coords = (
        grid.team0_cells[placement.indices[0]],
        grid.team0_cells[placement.indices[1]],
        grid.team0_cells[placement.indices[2]],
        grid.team1_cells[team1_indices[0]],
        grid.team1_cells[team1_indices[1]],
        grid.team1_cells[team1_indices[2]],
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
