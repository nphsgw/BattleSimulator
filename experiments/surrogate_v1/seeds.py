"""Explicit separation of training/search CRN seeds and hold-out seeds (§9.3, §12.2)."""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

NonNegativeInt = StrictInt


class SeedPlan(BaseModel):
    """Non-overlapping seed partitions enforced before any run begins."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    pilot_combat_seeds: tuple[StrictInt, ...] = Field(min_length=4)
    train_combat_seeds: tuple[StrictInt, ...] = Field(min_length=4)
    holdout_combat_seeds: tuple[StrictInt, ...] = Field(min_length=16)
    optimization_run_seeds: tuple[StrictInt, ...] = Field(min_length=35)

    @model_validator(mode="after")
    def _validate_disjoint(self) -> Self:
        groups = {
            "pilot_combat_seeds": self.pilot_combat_seeds,
            "train_combat_seeds": self.train_combat_seeds,
            "holdout_combat_seeds": self.holdout_combat_seeds,
            "optimization_run_seeds": self.optimization_run_seeds,
        }
        for name, values in groups.items():
            if any(v < 0 for v in values):
                raise ValueError(f"{name} must contain non-negative integers")
            if len(set(values)) != len(values):
                raise ValueError(f"{name} must not contain duplicates")
        combat_sets = (
            ("pilot", set(self.pilot_combat_seeds)),
            ("train", set(self.train_combat_seeds)),
            ("holdout", set(self.holdout_combat_seeds)),
        )
        for i in range(len(combat_sets)):
            for j in range(i + 1, len(combat_sets)):
                overlap = combat_sets[i][1] & combat_sets[j][1]
                if overlap:
                    raise ValueError(
                        f"{combat_sets[i][0]} and {combat_sets[j][0]} combat seeds "
                        f"must be disjoint; overlap={sorted(overlap)[:5]}"
                    )
        return self


def default_seed_plan(num_runs: int = 36) -> SeedPlan:
    """Default disjoint CRN / hold-out / run seed pools."""
    return SeedPlan(
        pilot_combat_seeds=tuple(range(5000, 5032)),
        train_combat_seeds=tuple(range(1000, 1064)),
        holdout_combat_seeds=tuple(range(9000, 9064)),
        optimization_run_seeds=tuple(range(20000, 20000 + num_runs)),
    )
