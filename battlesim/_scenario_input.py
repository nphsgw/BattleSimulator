"""Strict, external-input models for scenario configuration."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Annotated, Literal, Protocol, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictBool,
    StrictInt,
    StrictStr,
    model_validator,
)

PositiveInt = Annotated[StrictInt, Field(gt=0)]
NonNegativeInt = Annotated[StrictInt, Field(ge=0)]
PositiveFloat = Annotated[FiniteFloat, Field(gt=0)]
# Same floor as Terrain.res_ so that the boundary and Terrain agree.
TerrainResolution = Annotated[FiniteFloat, Field(ge=1e-8)]
Probability = Annotated[FiniteFloat, Field(ge=0, le=1)]
NonEmptyString = Annotated[StrictStr, Field(min_length=1)]

PositionDistribution = Literal[
    "beta",
    "binomial",
    "chisquare",
    "exponential",
    "laplace",
    "lognormal",
    "normal",
    "uniform",
]
TargetAI = Literal[
    "nearest",
    "random",
    "close_weak",
    "weakest",
    "highest_threat",
    "focus_fire",
    "objective_priority",
]
DecisionAI = Literal["aggressive", "hit_and_run"]
TerrainForm = Literal["grid", "contour"]


class StrictInputModel(BaseModel):
    """Common policy for data crossing into the simulation."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class ObjectiveZoneInput(StrictInputModel):
    x: FiniteFloat
    y: FiniteFloat
    radius: PositiveFloat
    capture_ticks: PositiveInt


class CoverZoneInput(StrictInputModel):
    x: FiniteFloat
    y: FiniteFloat
    radius: PositiveFloat
    hit_multiplier: Probability = 0.6


class UnitPositionInput(StrictInputModel):
    x: FiniteFloat
    y: FiniteFloat


def check_position_parameters(distribution: str, values: list[float]) -> None:
    """Reject NumPy-invalid arguments (see docs/current-spec.md, Sampling table)."""
    count = len(values)
    allowed = _POSITION_ARITY[distribution]
    if count not in allowed:
        expected = " or ".join(str(item) for item in allowed)
        raise ValueError(
            f"position_parameters for {distribution!r} must contain "
            f"{expected} value(s), got {count}"
        )
    if distribution == "beta" and not all(value > 0 for value in values):
        raise ValueError("beta position_parameters (a, b) must be positive")
    if distribution == "binomial":
        n, p = values
        if n < 0 or n != int(n):
            raise ValueError("binomial n must be a non-negative integer value")
        if not 0 <= p <= 1:
            raise ValueError("binomial p must be in [0, 1]")
    if distribution == "chisquare" and values[0] <= 0:
        raise ValueError("chisquare df must be positive")
    if distribution == "exponential" and values and values[0] < 0:
        raise ValueError("exponential scale must be non-negative")
    if distribution in {"laplace", "lognormal", "normal"} and count == 2:
        if values[1] < 0:
            raise ValueError(f"{distribution} scale/sigma must be non-negative")
    if distribution == "uniform":
        low = values[0] if values else 0.0
        high = values[1] if count == 2 else 1.0
        if low > high:
            raise ValueError("uniform low must not exceed high")


_POSITION_ARITY: dict[str, tuple[int, ...]] = {
    "beta": (2,),
    "binomial": (2,),
    "chisquare": (1,),
    "exponential": (0, 1),
    "laplace": (0, 1, 2),
    "lognormal": (0, 1, 2),
    "normal": (0, 1, 2),
    "uniform": (0, 1, 2),
}


class BattleRulesInput(StrictInputModel):
    tick_seconds: PositiveFloat = 1.0
    max_ticks: PositiveInt = 100
    stalemate_ticks: PositiveInt = 20
    simultaneous: StrictBool = True
    line_of_sight: StrictBool = True
    collision: StrictBool = True
    slope_movement: StrictBool = True
    covers: list[CoverZoneInput] = Field(default_factory=list)
    objectives: list[ObjectiveZoneInput] = Field(default_factory=list)


class ArmySpecInput(StrictInputModel):
    name: NonEmptyString
    count: PositiveInt
    position_distribution: PositionDistribution = "normal"
    position_parameters: list[FiniteFloat] = Field(default_factory=list)
    initial_positions: list[UnitPositionInput] | None = None
    init_ai: TargetAI = "nearest"
    rolling_ai: TargetAI = "nearest"
    decision_ai: DecisionAI = "aggressive"
    doctrine_weights: list[FiniteFloat] = Field(
        default_factory=lambda: [0.25, 0.15, 0.5, 0.1],
        min_length=4,
        max_length=4,
    )

    @model_validator(mode="after")
    def validate_doctrine_weights(self) -> Self:
        check_position_parameters(self.position_distribution, self.position_parameters)
        if any(weight < 0 for weight in self.doctrine_weights):
            raise ValueError("doctrine_weights must be non-negative")
        if sum(self.doctrine_weights) <= 0:
            raise ValueError("doctrine_weights must contain a positive value")
        if (
            self.initial_positions is not None
            and len(self.initial_positions) != self.count
        ):
            raise ValueError("initial_positions must contain exactly count positions")
        return self


class UnitIdentity(Protocol):
    """The fields of an inline unit table entry that cross-field checks need."""

    @property
    def name(self) -> str: ...
    @property
    def allegiance(self) -> str: ...
    @property
    def team_id(self) -> int: ...


def check_unit_table(units: Iterable[UnitIdentity], army_names: Iterable[str]) -> None:
    """Reject inline unit tables that a database file could not have produced."""
    names: set[str] = set()
    team_of_allegiance: dict[str, int] = {}
    allegiance_of_team: dict[int, str] = {}
    for unit in units:
        name = unit.name.lower()
        if name in names:
            raise ValueError(f"units contains {unit.name!r} more than once")
        names.add(name)
        team = team_of_allegiance.setdefault(unit.allegiance, unit.team_id)
        allegiance = allegiance_of_team.setdefault(unit.team_id, unit.allegiance)
        if team != unit.team_id or allegiance != unit.allegiance:
            raise ValueError(
                f"units[{unit.name!r}]: allegiance {unit.allegiance!r} and team_id "
                f"{unit.team_id} conflict with another unit"
            )
    for army_name in army_names:
        if army_name.lower() not in names:
            raise ValueError(f"army {army_name!r} is not in units")


class UnitStatsInput(StrictInputModel):
    """One row of an inline unit table; bounds match `check_unit_file`."""

    name: NonEmptyString
    allegiance: NonEmptyString
    team_id: Annotated[StrictInt, Field(ge=0, le=255)]
    hp: PositiveFloat
    armor: Annotated[FiniteFloat, Field(ge=0)]
    damage: Annotated[FiniteFloat, Field(ge=0)]
    accuracy: Annotated[FiniteFloat, Field(ge=0, le=100)]
    miss: Annotated[FiniteFloat, Field(ge=0, le=100)]
    movement_speed: Annotated[FiniteFloat, Field(ge=0)]
    range: PositiveFloat
    attack_interval: Annotated[FiniteFloat, Field(ge=1)] = 1.0
    radius: PositiveFloat = 0.1


class BattleScenarioInput(StrictInputModel):
    armies: list[ArmySpecInput]
    database: NonEmptyString | None = None
    units: list[UnitStatsInput] | None = None
    bounds: list[FiniteFloat] = Field(
        default_factory=lambda: [0.0, 10.0, 0.0, 10.0],
        min_length=4,
        max_length=4,
    )
    terrain: TerrainForm | None = None
    terrain_resolution: TerrainResolution = 0.1
    seed: NonNegativeInt = 0
    family: NonEmptyString = "default"
    rules: BattleRulesInput = Field(default_factory=BattleRulesInput)

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        if len(self.armies) < 2:
            raise ValueError("scenario must contain at least two armies")
        xmin, xmax, ymin, ymax = self.bounds
        if xmin >= xmax:
            raise ValueError("scenario xmin must be less than xmax")
        if ymin >= ymax:
            raise ValueError("scenario ymin must be less than ymax")
        if self.units is not None:
            if self.database is not None:
                raise ValueError("scenario must not set both database and units")
            check_unit_table(self.units, (army.name for army in self.armies))
        for army_index, army in enumerate(self.armies):
            if army.initial_positions is None:
                continue
            for unit_index, position in enumerate(army.initial_positions):
                if not xmin <= position.x <= xmax:
                    raise ValueError(
                        "armies."
                        f"{army_index}.initial_positions.{unit_index}.x "
                        "must be inside scenario bounds"
                    )
                if not ymin <= position.y <= ymax:
                    raise ValueError(
                        "armies."
                        f"{army_index}.initial_positions.{unit_index}.y "
                        "must be inside scenario bounds"
                    )
        return self
