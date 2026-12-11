"""Strict configuration contracts for surrogate experiments (Phase 0-5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictInt,
    StrictStr,
    model_validator,
)

import battlesim as bsm
from battlesim.contracts import DATASET_SCHEMA_VERSION

SURROGATE_V1_RULES_VERSION = "1.1"

PositiveInt = Annotated[StrictInt, Field(gt=0)]
NonNegativeInt = Annotated[StrictInt, Field(ge=0)]
PositiveFloat = Annotated[FiniteFloat, Field(gt=0)]


class StrictExperimentModel(BaseModel):
    """Strict external contract for experiment settings and frozen configs."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class ExperimentBounds(StrictExperimentModel):
    xmin: FiniteFloat = 0.0
    xmax: FiniteFloat = 10.0
    ymin: FiniteFloat = 0.0
    ymax: FiniteFloat = 10.0
    terrain_resolution: Annotated[FiniteFloat, Field(ge=1e-8)] = 0.25

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.xmin >= self.xmax or self.ymin >= self.ymax:
            raise ValueError("bounds must satisfy xmin < xmax and ymin < ymax")
        return self

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.xmin, self.xmax, self.ymin, self.ymax)


class UnitRoleSpec(StrictExperimentModel):
    """Fixed unit definition used across first-stage 2v2 experiments."""

    name: Annotated[StrictStr, Field(min_length=1)]
    allegiance: Annotated[StrictStr, Field(min_length=1)]
    team_id: Annotated[StrictInt, Field(ge=0, le=255)]
    hp: PositiveFloat
    armor: Annotated[FiniteFloat, Field(ge=0)]
    damage: Annotated[FiniteFloat, Field(ge=0)]
    accuracy: Annotated[FiniteFloat, Field(ge=0, le=100)]
    miss: Annotated[FiniteFloat, Field(ge=0, le=100)]
    movement_speed: Annotated[FiniteFloat, Field(ge=0)]
    range: PositiveFloat
    attack_interval: Annotated[FiniteFloat, Field(ge=1)] = 1.0
    radius: PositiveFloat = 0.3
    init_ai: Literal[
        "nearest",
        "random",
        "close_weak",
        "weakest",
        "highest_threat",
        "focus_fire",
        "objective_priority",
    ] = "nearest"
    rolling_ai: Literal[
        "nearest",
        "random",
        "close_weak",
        "weakest",
        "highest_threat",
        "focus_fire",
        "objective_priority",
    ] = "nearest"
    decision_ai: Literal["aggressive", "hit_and_run"] = "aggressive"

    def to_unit_stats(self) -> bsm.UnitStats:
        return bsm.UnitStats(
            name=self.name,
            allegiance=self.allegiance,
            team_id=self.team_id,
            hp=self.hp,
            armor=self.armor,
            damage=self.damage,
            accuracy=self.accuracy,
            miss=self.miss,
            movement_speed=self.movement_speed,
            range=self.range,
            attack_interval=self.attack_interval,
            radius=self.radius,
        )


# Symmetric 2v2 roles: each side fields 1 durable vanguard + 1 ranged marksman.
# Placing the marksman on high ground/cover while screening with the vanguard
# creates genuine spatial trade-offs between win probability, survival, and speed.
DEFAULT_UNITS_2V2: tuple[UnitRoleSpec, ...] = (
    UnitRoleSpec(
        name="a_vanguard",
        allegiance="TeamA",
        team_id=0,
        hp=55.0,
        armor=8.0,
        damage=18.0,
        accuracy=78.0,
        miss=10.0,
        movement_speed=1.35,
        range=1.6,
        attack_interval=1.0,
        radius=0.35,
        init_ai="nearest",
        rolling_ai="close_weak",
        decision_ai="aggressive",
    ),
    UnitRoleSpec(
        name="a_marksman",
        allegiance="TeamA",
        team_id=0,
        hp=35.0,
        armor=4.0,
        damage=22.0,
        accuracy=75.0,
        miss=12.0,
        movement_speed=1.15,
        range=4.2,
        attack_interval=1.5,
        radius=0.30,
        init_ai="weakest",
        rolling_ai="weakest",
        decision_ai="aggressive",
    ),
    UnitRoleSpec(
        name="b_vanguard",
        allegiance="TeamB",
        team_id=1,
        hp=55.0,
        armor=8.0,
        damage=18.0,
        accuracy=78.0,
        miss=10.0,
        movement_speed=1.35,
        range=1.6,
        attack_interval=1.0,
        radius=0.35,
        init_ai="nearest",
        rolling_ai="close_weak",
        decision_ai="aggressive",
    ),
    UnitRoleSpec(
        name="b_marksman",
        allegiance="TeamB",
        team_id=1,
        hp=35.0,
        armor=4.0,
        damage=22.0,
        accuracy=75.0,
        miss=12.0,
        movement_speed=1.15,
        range=4.2,
        attack_interval=1.5,
        radius=0.30,
        init_ai="weakest",
        rolling_ai="weakest",
        decision_ai="aggressive",
    ),
)


class BudgetAllocation(StrictExperimentModel):
    """Fixed simulation budget split into candidates x CRN combat seeds."""

    name: Literal["candidate_heavy", "seed_heavy"]
    candidates_per_run: PositiveInt
    combat_seeds_per_candidate: PositiveInt
    initial_doe_candidates: PositiveInt
    batch_size: PositiveInt

    @model_validator(mode="after")
    def _valid_budget(self) -> Self:
        if self.initial_doe_candidates >= self.candidates_per_run:
            raise ValueError("initial_doe_candidates must be < candidates_per_run")
        return self

    @property
    def total_trials_per_run(self) -> int:
        return self.candidates_per_run * self.combat_seeds_per_candidate


class PrimaryConfig(StrictExperimentModel):
    """Pre-registered primary configuration (§8.4, §8.5, §9.1)."""

    infill_rule: Literal["uncertainty_aware", "prediction_only"] = "uncertainty_aware"
    budget_allocation: BudgetAllocation
    sensitivity_budget_allocation: BudgetAllocation
    bottleneck_channels_k: PositiveInt = 8
    ensemble_size: PositiveInt = 5
    runs_per_condition: Annotated[StrictInt, Field(ge=35)] = 36
    alpha: Annotated[FiniteFloat, Field(gt=0, lt=1)] = 0.05
    target_effect_a12: Annotated[FiniteFloat, Field(gt=0.5, lt=1.0)] = 0.71
    target_power: Annotated[FiniteFloat, Field(gt=0, lt=1)] = 0.80


class FrozenExperimentConfig(StrictExperimentModel):
    """Frozen Phase 1 configuration consumed by Phase 2-5 without modification."""

    rules_version: StrictStr = SURROGATE_V1_RULES_VERSION
    dataset_schema_version: StrictStr = DATASET_SCHEMA_VERSION
    max_ticks: PositiveInt = 60
    stalemate_ticks: PositiveInt = 20
    bounds: ExperimentBounds = Field(default_factory=ExperimentBounds)
    objectives: tuple[StrictStr, StrictStr]
    objective_spearman_rho: FiniteFloat
    hypervolume_reference_point: tuple[FiniteFloat, FiniteFloat]
    regret_normalization_min: tuple[FiniteFloat, FiniteFloat]
    regret_normalization_max: tuple[FiniteFloat, FiniteFloat]
    regret_weight_count: PositiveInt = 21
    regret_augmented_rho: PositiveFloat = 0.05
    h3_noninferiority_delta: PositiveFloat
    primary: PrimaryConfig
    terrain_families_confirmatory: tuple[StrictStr, ...]
    terrain_families_ood: tuple[StrictStr, ...]
    h1c_training_sizes: tuple[PositiveInt, ...] = (100, 400, 1600)
    pilot_summary: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_frozen_invariants(self) -> Self:
        if self.rules_version != SURROGATE_V1_RULES_VERSION:
            raise ValueError(f"rules_version must match {SURROGATE_V1_RULES_VERSION!r}")
        if self.dataset_schema_version != DATASET_SCHEMA_VERSION:
            raise ValueError(
                f"dataset_schema_version must match {DATASET_SCHEMA_VERSION!r}"
            )
        if self.objectives[0] == self.objectives[1]:
            raise ValueError("the two selected objectives must be distinct")
        for idx in range(2):
            if self.regret_normalization_min[idx] >= self.regret_normalization_max[idx]:
                raise ValueError("regret normalization bounds must be strictly ordered")
        return self

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))
