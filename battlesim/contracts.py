"""Versioned contracts shared by simulation, datasets, and surrogate tooling."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray

RULES_VERSION = "1.2"
RESULT_SCHEMA_VERSION = "1.0"
DATASET_SCHEMA_VERSION = "2.0"


class TerminationReason(StrEnum):
    """Why a tactical simulation stopped."""

    ELIMINATION = "elimination"
    MUTUAL_DESTRUCTION = "mutual_destruction"
    TIMEOUT = "timeout"
    STALEMATE = "stalemate"
    OBJECTIVE = "objective"


@dataclass(frozen=True)
class ObjectiveZone:
    """Circular zone captured by uncontested occupation."""

    x: float
    y: float
    radius: float
    capture_ticks: int

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in (self.x, self.y, self.radius)):
            raise ValueError("objective coordinates and radius must be finite")
        if self.radius <= 0:
            raise ValueError("objective radius must be positive")
        if type(self.capture_ticks) is not int or self.capture_ticks < 1:
            raise ValueError("objective capture_ticks must be a positive integer")


@dataclass(frozen=True)
class CoverZone:
    """Circular area that reduces incoming hit chance."""

    x: float
    y: float
    radius: float
    hit_multiplier: float = 0.6

    def __post_init__(self) -> None:
        if not all(
            math.isfinite(value)
            for value in (self.x, self.y, self.radius, self.hit_multiplier)
        ):
            raise ValueError("cover values must be finite")
        if self.radius <= 0:
            raise ValueError("cover radius must be positive")
        if not 0 <= self.hit_multiplier <= 1:
            raise ValueError("cover hit_multiplier must be in [0, 1]")


@dataclass(frozen=True)
class BattleRules:
    """Rules that affect outcomes and therefore participate in versioning."""

    version: str = RULES_VERSION
    tick_seconds: float = 1.0
    max_ticks: int = 100
    stalemate_ticks: int = 20
    simultaneous: bool = True
    line_of_sight: bool = True
    collision: bool = True
    slope_movement: bool = True
    covers: tuple[CoverZone, ...] = ()
    objectives: tuple[ObjectiveZone, ...] = ()

    def __post_init__(self) -> None:
        if self.version != RULES_VERSION:
            raise ValueError(f"rules version must be {RULES_VERSION!r}")
        boolean_fields = (
            self.simultaneous,
            self.line_of_sight,
            self.collision,
            self.slope_movement,
        )
        if not all(type(value) is bool for value in boolean_fields):
            raise TypeError("battle rule flags must be booleans")
        if not math.isfinite(self.tick_seconds):
            raise ValueError("battle rule numeric values must be finite")
        if self.tick_seconds <= 0:
            raise ValueError("tick_seconds must be positive")
        if type(self.max_ticks) is not int or self.max_ticks < 1:
            raise ValueError("max_ticks must be a positive integer")
        if type(self.stalemate_ticks) is not int or self.stalemate_ticks < 1:
            raise ValueError("stalemate_ticks must be a positive integer")


@dataclass(frozen=True)
class BattleEvent:
    """One auditable state transition."""

    tick: int
    kind: str
    actor_id: int
    target_id: int | None = None
    value: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TeamResult:
    """Terminal aggregate for one team."""

    team_id: int
    initial_units: int
    remaining_units: int
    remaining_hp: float
    remaining_armor: float
    team_label: str | None = None
    damage_dealt: float = 0.0
    damage_received: float = 0.0
    shots: int = 0
    hits: int = 0
    kills: int = 0
    movement: float = 0.0
    high_ground_ticks: int = 0
    cover_ticks: int = 0
    objective_ticks: int = 0
    spatial_dispersion: float = 0.0
    force_exchange_ratio: float | None = None


@dataclass(frozen=True)
class ResolvedUnit:
    """One unit as a trial actually started."""

    stable_id: int
    team_id: int
    unit: str
    x: float
    y: float


@dataclass(frozen=True, eq=False)
class TrialInput:
    """Exact inputs of one trial, kept in memory until a dataset export.

    See docs/dataset-contract.md (Raw Inputs). `units` is in stable-ID order and
    `terrain` is a read-only view that may be shared between trials.
    """

    scenario_json: str
    units: tuple[ResolvedUnit, ...]
    bounds: tuple[float, float, float, float]
    terrain: NDArray[np.float64]
    replayable: bool
    events_recorded: bool


@dataclass(frozen=True)
class BattleResult:
    """Versioned, serialization-friendly simulation result."""

    scenario_id: str
    trial_id: str
    seed: int
    simulator_version: str
    rules_version: str
    schema_version: str
    ticks: int
    termination_reason: TerminationReason
    winner_team_ids: tuple[int, ...]
    first_contact_tick: int | None
    teams: tuple[TeamResult, ...]
    scenario_features: dict[str, Any] = field(default_factory=dict)
    randomized_subsystems: tuple[str, ...] = ()
    events: tuple[BattleEvent, ...] = ()
    trial_input: TrialInput | None = field(default=None, repr=False, compare=False)

    @property
    def decided(self) -> bool:
        return bool(self.winner_team_ids)

    def to_dict(self, *, include_events: bool = True) -> dict[str, Any]:
        # trial_input is in-memory only and would otherwise deep-copy the terrain.
        record = asdict(replace(self, trial_input=None))
        record.pop("trial_input")
        record["termination_reason"] = self.termination_reason.value
        if not include_events:
            record.pop("events")
        return record
