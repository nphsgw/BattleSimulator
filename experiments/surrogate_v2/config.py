"""Strict configuration contracts for surrogate v2 experiments (docs/surrogate-v2-design.md)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Self

from pydantic import Field, FiniteFloat, StrictStr, model_validator

from battlesim.contracts import DATASET_SCHEMA_VERSION, RULES_VERSION
from experiments.surrogate_v1.config import (
    ExperimentBounds,
    PositiveFloat,
    PositiveInt,
    PrimaryConfig,
    StrictExperimentModel,
    UnitRoleSpec,
)

SURROGATE_V2_RULES_VERSION = RULES_VERSION  # "1.2"

# Symmetric 3v3 roles: vanguard (durable frontliner), marksman (long-range high-ground),
# flanker (fast mid-range hit_and_run skirrmisher).
DEFAULT_UNITS_3V3: tuple[UnitRoleSpec, ...] = (
    UnitRoleSpec(
        name="a_vanguard",
        allegiance="TeamA",
        team_id=0,
        hp=55.0,
        armor=10.0,
        damage=18.0,
        accuracy=78.0,
        miss=10.0,
        movement_speed=1.35,
        range=1.7,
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
        hp=32.0,
        armor=4.0,
        damage=22.0,
        accuracy=76.0,
        miss=12.0,
        movement_speed=1.10,
        range=4.3,
        attack_interval=1.5,
        radius=0.30,
        init_ai="weakest",
        rolling_ai="weakest",
        decision_ai="aggressive",
    ),
    UnitRoleSpec(
        name="a_flanker",
        allegiance="TeamA",
        team_id=0,
        hp=40.0,
        armor=5.0,
        damage=17.0,
        accuracy=78.0,
        miss=16.0,
        movement_speed=1.70,
        range=2.6,
        attack_interval=1.1,
        radius=0.30,
        init_ai="highest_threat",
        rolling_ai="close_weak",
        decision_ai="hit_and_run",
    ),
    UnitRoleSpec(
        name="b_vanguard",
        allegiance="TeamB",
        team_id=1,
        hp=55.0,
        armor=10.0,
        damage=18.0,
        accuracy=78.0,
        miss=10.0,
        movement_speed=1.35,
        range=1.7,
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
        hp=32.0,
        armor=4.0,
        damage=22.0,
        accuracy=76.0,
        miss=12.0,
        movement_speed=1.10,
        range=4.3,
        attack_interval=1.5,
        radius=0.30,
        init_ai="weakest",
        rolling_ai="weakest",
        decision_ai="aggressive",
    ),
    UnitRoleSpec(
        name="b_flanker",
        allegiance="TeamB",
        team_id=1,
        hp=40.0,
        armor=5.0,
        damage=17.0,
        accuracy=78.0,
        miss=16.0,
        movement_speed=1.70,
        range=2.6,
        attack_interval=1.1,
        radius=0.30,
        init_ai="highest_threat",
        rolling_ai="close_weak",
        decision_ai="hit_and_run",
    ),
)

INITIAL_TEAM_DURABILITY_3V3: float = sum(
    u.hp + u.armor for u in DEFAULT_UNITS_3V3 if u.team_id == 0
)


class FrozenExperimentConfigV2(StrictExperimentModel):
    """Frozen Phase 1 v2 configuration consumed by Phase 2-5 without modification."""

    rules_version: StrictStr = SURROGATE_V2_RULES_VERSION
    dataset_schema_version: StrictStr = DATASET_SCHEMA_VERSION
    max_ticks: PositiveInt = 80
    stalemate_ticks: PositiveInt = 25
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
        if self.rules_version != SURROGATE_V2_RULES_VERSION:
            raise ValueError(f"rules_version must match {SURROGATE_V2_RULES_VERSION!r}")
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
