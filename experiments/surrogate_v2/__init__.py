"""Surrogate model experiment v2 (rules 1.2, 3v3 team-0 optimization)."""

from __future__ import annotations

from experiments.surrogate_v2.config import (
    DEFAULT_UNITS_3V3,
    INITIAL_TEAM_DURABILITY_3V3,
    SURROGATE_V2_RULES_VERSION,
)
from experiments.surrogate_v2.metrics import aggregate_candidate_objectives_v2
from experiments.surrogate_v2.placement_grid import (
    PlacementGridV2,
    Team0Placement,
    default_placement_grid_v2,
    repair_team0_placement,
    sample_feasible_team0_placements,
    select_fixed_team1_indices,
)

__all__ = [
    "DEFAULT_UNITS_3V3",
    "INITIAL_TEAM_DURABILITY_3V3",
    "PlacementGridV2",
    "SURROGATE_V2_RULES_VERSION",
    "Team0Placement",
    "aggregate_candidate_objectives_v2",
    "default_placement_grid_v2",
    "repair_team0_placement",
    "sample_feasible_team0_placements",
    "select_fixed_team1_indices",
]
