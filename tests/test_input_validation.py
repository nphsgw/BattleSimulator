"""Adversarial tests for values crossing the scenario trust boundary."""

from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

import battlesim as bsm


def valid_scenario() -> dict[str, object]:
    return {
        "armies": [
            {"name": "B1 battledroid", "count": 1},
            {"name": "Clone Trooper", "count": 1},
        ]
    }


@pytest.mark.parametrize("count", [True, 1.9, "1"])
def test_count_rejects_implicit_integer_conversion(count: object) -> None:
    with pytest.raises(ValidationError):
        bsm.ArmySpec.from_mapping({"name": "Clone Trooper", "count": count})


def test_unknown_scenario_key_is_rejected() -> None:
    scenario = valid_scenario()
    scenario["terrain_resoluton"] = 0.1

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        bsm.BattleScenario.from_mapping(scenario)


def test_rules_version_is_not_a_scenario_input() -> None:
    """Claim: result rules_version is provenance, not an input.

    Basis: docs/current-spec.md (TOML scenario inputs) and AGENTS.md (rules
    version is a single code constant). A TOML value must not relabel results.
    """
    scenario = valid_scenario()
    scenario["rules"] = {"version": "9.9"}

    with pytest.raises(ValidationError) as error:
        bsm.BattleScenario.from_mapping(scenario)

    assert error.value.errors()[0]["loc"] == ("rules", "version")
    assert error.value.errors()[0]["type"] == "extra_forbidden"


def test_scenario_result_records_the_rules_version_constant() -> None:
    scenario = valid_scenario()
    scenario["bounds"] = [-50.0, 50.0, -50.0, 50.0]
    battle = bsm.BattleScenario.from_mapping(scenario).run(seed=0)

    assert battle.result_ is not None
    assert battle.result_.rules_version == "1.0"


def test_rules_cover_hit_multiplier_is_not_a_scenario_input() -> None:
    """Claim: a setting that has no effect is rejected, not silently ignored.

    Basis: docs/current-spec.md (Sampling section) and AGENTS.md (invalid input is
    not silently corrected). Per-cover hit_multiplier is the only cover input.
    """
    scenario = valid_scenario()
    scenario["rules"] = {"cover_hit_multiplier": 0.1}

    with pytest.raises(ValidationError) as error:
        bsm.BattleScenario.from_mapping(scenario)

    assert error.value.errors()[0]["loc"] == ("rules", "cover_hit_multiplier")
    assert error.value.errors()[0]["type"] == "extra_forbidden"


@pytest.mark.parametrize("resolution", [0.0, -1.0, 1e-9, 9.9e-9])
def test_terrain_resolution_below_terrain_minimum_is_rejected(
    resolution: float,
) -> None:
    """Claim: the boundary uses the same 1e-8 floor as Terrain.res_.

    Basis: docs/current-spec.md (Input Validation Examples). Rejection must happen
    before the simulation starts, with the field location.
    """
    scenario = valid_scenario()
    scenario["terrain_resolution"] = resolution

    with pytest.raises(ValidationError) as error:
        bsm.BattleScenario.from_mapping(scenario)

    assert error.value.errors()[0]["loc"] == ("terrain_resolution",)


def test_terrain_resolution_at_terrain_minimum_is_accepted() -> None:
    scenario = valid_scenario()
    scenario["terrain_resolution"] = 1e-8

    assert bsm.BattleScenario.from_mapping(scenario).terrain_resolution == 1e-8


def _army_with_distribution(
    distribution: str, parameters: list[float]
) -> dict[str, object]:
    scenario = valid_scenario()
    armies = cast(list[dict[str, object]], scenario["armies"])
    armies[0]["position_distribution"] = distribution
    armies[0]["position_parameters"] = parameters
    return scenario


@pytest.mark.parametrize(
    ("distribution", "parameters"),
    [
        ("beta", [1.0]),
        ("beta", [1.0, 2.0, 3.0]),
        ("beta", [0.0, 1.0]),
        ("beta", [1.0, -1.0]),
        ("binomial", [10.0]),
        ("binomial", [-1.0, 0.5]),
        ("binomial", [1.5, 0.5]),
        ("binomial", [3.0, 1.5]),
        ("binomial", [3.0, -0.1]),
        ("chisquare", []),
        ("chisquare", [0.0]),
        ("chisquare", [1.0, 2.0]),
        ("exponential", [-1.0]),
        ("exponential", [1.0, 2.0]),
        ("laplace", [0.0, -1.0]),
        ("lognormal", [0.0, -1.0]),
        ("normal", [0.0, -1.0]),
        ("normal", [0.0, 1.0, 2.0]),
        ("uniform", [2.0, 1.0]),
        ("uniform", [5.0]),
        ("uniform", [0.0, 1.0, 2.0]),
    ],
)
def test_position_parameters_are_checked_against_the_distribution(
    distribution: str, parameters: list[float]
) -> None:
    """Claim: invalid distribution arguments are rejected before the run starts,
    naming the army, instead of failing inside NumPy during sampling.

    Basis: docs/current-spec.md (Sampling table). Expected values come from the
    NumPy argument domains written out in that table, not from the validator.
    """
    with pytest.raises(ValidationError) as error:
        bsm.BattleScenario.from_mapping(
            _army_with_distribution(distribution, parameters)
        )

    assert error.value.errors()[0]["loc"][:2] == ("armies", 0)


@pytest.mark.parametrize(
    ("distribution", "parameters"),
    [
        ("beta", [2.0, 5.0]),
        ("binomial", [10.0, 0.5]),
        ("binomial", [0.0, 0.0]),
        ("chisquare", [3.0]),
        ("exponential", []),
        ("exponential", [0.0]),
        ("laplace", [1.0, 0.0]),
        ("lognormal", [0.0, 0.0]),
        ("normal", []),
        ("normal", [1.0]),
        ("normal", [0.0, 0.0]),
        ("uniform", []),
        ("uniform", [0.5]),
        ("uniform", [1.0, 1.0]),
        ("uniform", [0.0, 1.0]),
    ],
)
def test_valid_position_parameters_are_accepted_and_sample(
    distribution: str, parameters: list[float]
) -> None:
    scenario = bsm.BattleScenario.from_mapping(
        _army_with_distribution(distribution, parameters)
    )

    assert scenario.armies[0].position_parameters == tuple(parameters)
    # Every accepted combination must also be accepted by NumPy at run time.
    sampling = bsm.Sampling(distribution, *parameters)
    assert sampling.sample(3, rng=np.random.default_rng(0)).shape == (3,)


@pytest.mark.parametrize(
    "bounds",
    [
        [10.0, 0.0, 0.0, 10.0],
        [0.0, 0.0, 0.0, 10.0],
        [0.0, 10.0, 5.0, 5.0],
    ],
)
def test_bounds_must_be_ordered_and_non_degenerate(bounds: list[float]) -> None:
    scenario = valid_scenario()
    scenario["bounds"] = bounds

    with pytest.raises(ValidationError, match="must be less than"):
        bsm.BattleScenario.from_mapping(scenario)


@given(st.sampled_from([math.nan, math.inf, -math.inf]))
def test_non_finite_terrain_resolution_is_rejected(value: float) -> None:
    scenario = valid_scenario()
    scenario["terrain_resolution"] = value

    with pytest.raises(ValidationError):
        bsm.BattleScenario.from_mapping(scenario)


@given(st.sampled_from([math.nan, math.inf, -math.inf]))
def test_non_finite_doctrine_weight_is_rejected(value: float) -> None:
    with pytest.raises(ValidationError):
        bsm.ArmySpec.from_mapping(
            {
                "name": "Clone Trooper",
                "count": 1,
                "doctrine_weights": [value, 0.0, 0.0, 0.0],
            }
        )


def test_closed_configuration_values_are_rejected_early() -> None:
    with pytest.raises(ValidationError):
        bsm.ArmySpec.from_mapping(
            {
                "name": "Clone Trooper",
                "count": 1,
                "rolling_ai": "typo",
            }
        )


def test_nested_rule_flags_do_not_accept_integers() -> None:
    scenario = valid_scenario()
    scenario["rules"] = {"line_of_sight": 1}

    with pytest.raises(ValidationError):
        bsm.BattleScenario.from_mapping(scenario)


@pytest.mark.parametrize("seed", [True, 1.9, "1"])
def test_direct_battle_seed_rejects_implicit_conversion(seed: object) -> None:
    with pytest.raises(TypeError):
        bsm.Battle(seed=cast(Any, seed), use_tqdm=False)
    battle = bsm.Battle(use_tqdm=False)
    with pytest.raises(TypeError):
        battle.simulate(seed=cast(Any, seed))


@pytest.mark.parametrize("count", [True, 1.9, "1"])
def test_simulate_k_rejects_non_integer_trial_count(count: object) -> None:
    battle = bsm.Battle(use_tqdm=False)

    with pytest.raises(TypeError):
        battle.simulate_k(cast(Any, count))


def test_direct_domain_construction_rejects_non_finite_values() -> None:
    with pytest.raises(ValueError, match="finite"):
        bsm.ObjectiveZone(0.0, 0.0, math.nan, 1)
    with pytest.raises(ValueError, match="finite"):
        bsm.ArmySpec(
            "Clone Trooper",
            1,
            doctrine_weights=(math.nan, 0.0, 0.0, 0.0),
        )
    with pytest.raises(ValueError, match="finite"):
        bsm.Composite(
            "Clone Trooper",
            1,
            doctrine_weights=(math.nan, 0.0, 0.0, 0.0),
        )
    with pytest.raises(ValueError, match="finite"):
        bsm.Terrain(res=math.nan)


def test_direct_rule_flags_must_be_booleans() -> None:
    with pytest.raises(TypeError, match="booleans"):
        bsm.BattleRules(line_of_sight=cast(Any, 1))


def test_initial_positions_must_match_army_count() -> None:
    with pytest.raises(ValidationError, match="exactly count"):
        bsm.ArmySpec.from_mapping(
            {
                "name": "Clone Trooper",
                "count": 2,
                "initial_positions": [{"x": 1.0, "y": 2.0}],
            }
        )


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_initial_positions_must_be_finite(value: float) -> None:
    with pytest.raises(ValidationError):
        bsm.ArmySpec.from_mapping(
            {
                "name": "Clone Trooper",
                "count": 1,
                "initial_positions": [{"x": value, "y": 2.0}],
            }
        )


def test_initial_positions_must_be_inside_scenario_bounds() -> None:
    scenario = valid_scenario()
    armies = cast(list[dict[str, object]], scenario["armies"])
    armies[0]["initial_positions"] = [{"x": -0.1, "y": 2.0}]

    with pytest.raises(ValidationError, match="must be inside scenario bounds"):
        bsm.BattleScenario.from_mapping(scenario)
