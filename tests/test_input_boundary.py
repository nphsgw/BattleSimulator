"""Scenario input boundary tests for nested models, locations and TOML files.

Claims (docs/implementation-rules.md "Testing Rules", AGENTS.md "Validation
Gates"): every external input is rejected before the simulation starts, with the
failing location, for boundary values, non-finite numbers, bool/number confusion,
unknown keys and cross-field constraints. Expected acceptance sets are written out
here from the documented constraints, not produced by the validator. Non-goals:
simulation semantics.
"""

from __future__ import annotations

import copy
import math
import shutil
import tomllib
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

import battlesim as bsm

ROOT = Path(__file__).resolve().parent.parent


def base() -> dict[str, Any]:
    return {
        "armies": [
            {
                "name": "B1 battledroid",
                "count": 1,
                "initial_positions": [{"x": 1.0, "y": 2.0}],
            },
            {"name": "Clone Trooper", "count": 1},
        ],
        "rules": {
            "covers": [{"x": 1.0, "y": 1.0, "radius": 1.0}],
            "objectives": [{"x": 5.0, "y": 5.0, "radius": 1.0, "capture_ticks": 3}],
        },
    }


def with_value(path: tuple[str | int, ...], value: object) -> dict[str, Any]:
    data = base()
    cursor: Any = data
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = value
    return data


def first_error(data: dict[str, Any]) -> dict[str, Any]:
    with pytest.raises(ValidationError) as error:
        bsm.BattleScenario.from_mapping(data)
    return dict(error.value.errors()[0])


def test_base_scenario_is_valid() -> None:
    bsm.BattleScenario.from_mapping(base())


NAN = math.nan
INF = math.inf

REJECTED_FIELDS: list[tuple[tuple[str | int, ...], object]] = [
    # integers: boundary values and bool/float/str confusion
    (("armies", 0, "count"), 0),
    (("armies", 0, "count"), -1),
    (("armies", 0, "count"), True),
    (("seed",), -1),
    (("seed",), True),
    (("seed",), 1.5),
    (("rules", "max_ticks"), 0),
    (("rules", "max_ticks"), True),
    (("rules", "max_ticks"), 1.5),
    (("rules", "stalemate_ticks"), 0),
    (("rules", "stalemate_ticks"), True),
    (("rules", "objectives", 0, "capture_ticks"), 0),
    (("rules", "objectives", 0, "capture_ticks"), True),
    # positive / finite floats
    (("rules", "tick_seconds"), 0.0),
    (("rules", "tick_seconds"), -1.0),
    (("rules", "tick_seconds"), NAN),
    (("rules", "tick_seconds"), True),
    (("terrain_resolution",), True),
    (("rules", "covers", 0, "radius"), 0.0),
    (("rules", "covers", 0, "radius"), NAN),
    (("rules", "covers", 0, "x"), INF),
    (("rules", "covers", 0, "y"), NAN),
    (("rules", "covers", 0, "hit_multiplier"), -0.1),
    (("rules", "covers", 0, "hit_multiplier"), 1.1),
    (("rules", "covers", 0, "hit_multiplier"), NAN),
    (("rules", "objectives", 0, "radius"), 0.0),
    (("rules", "objectives", 0, "radius"), -INF),
    (("rules", "objectives", 0, "x"), NAN),
    (("rules", "objectives", 0, "y"), INF),
    (("armies", 0, "initial_positions", 0, "y"), NAN),
    (("armies", 0, "initial_positions", 0, "x"), True),
    (("armies", 0, "position_parameters"), [True]),
    # bool flags are strict in both directions
    (("rules", "line_of_sight"), 1),
    (("rules", "collision"), 0),
    (("rules", "slope_movement"), 1),
    (("rules", "simultaneous"), "yes"),
    # strings and closed value sets
    (("armies", 0, "name"), ""),
    (("armies", 0, "name"), 5),
    (("family",), ""),
    (("family",), 7),
    (("database",), 5),
    (("terrain",), "marble"),
    (("armies", 0, "position_distribution"), "gamma"),
    (("armies", 0, "init_ai"), "smart"),
    (("armies", 0, "rolling_ai"), "smart"),
    (("armies", 0, "decision_ai"), "berserk"),
]


@pytest.mark.parametrize(("path", "value"), REJECTED_FIELDS)
def test_invalid_field_is_rejected_at_its_location(
    path: tuple[str | int, ...], value: object
) -> None:
    error = first_error(with_value(path, value))

    assert tuple(error["loc"])[: len(path)] == path


@pytest.mark.parametrize(
    "bounds",
    [[0.0, 10.0, 0.0], [0.0, 10.0, 0.0, 10.0, 1.0], []],
)
def test_bounds_length_is_checked(bounds: list[float]) -> None:
    assert tuple(first_error(with_value(("bounds",), bounds))["loc"]) == ("bounds",)


@pytest.mark.parametrize("index", [0, 1, 2, 3])
@pytest.mark.parametrize("value", [NAN, INF, -INF, True])
def test_every_bounds_element_must_be_a_finite_number(
    index: int, value: object
) -> None:
    bounds: list[object] = [0.0, 10.0, 0.0, 10.0]
    bounds[index] = value

    assert tuple(first_error(with_value(("bounds",), bounds))["loc"]) == (
        "bounds",
        index,
    )


@pytest.mark.parametrize("weights", [[1, 1, 1], [1, 1, 1, 1, 1], []])
def test_doctrine_weights_length_is_checked(weights: list[float]) -> None:
    error = first_error(with_value(("armies", 0, "doctrine_weights"), weights))

    assert tuple(error["loc"]) == ("armies", 0, "doctrine_weights")


@pytest.mark.parametrize("weights", [[0, 0, 0, 0], [1, -0.1, 1, 1], [1, 1, 1, NAN]])
def test_doctrine_weight_values_are_checked(weights: list[float]) -> None:
    error = first_error(with_value(("armies", 0, "doctrine_weights"), weights))

    assert tuple(error["loc"])[:2] == ("armies", 0)


@pytest.mark.parametrize(
    "path",
    [
        ("armies", 0),
        ("rules",),
        ("rules", "covers", 0),
        ("rules", "objectives", 0),
        ("armies", 0, "initial_positions", 0),
    ],
)
def test_unknown_key_is_rejected_in_every_nested_model(
    path: tuple[str | int, ...],
) -> None:
    data = base()
    cursor: Any = data
    for key in path:
        cursor = cursor[key]
    cursor["unexpected"] = 1

    error = first_error(data)

    assert error["type"] == "extra_forbidden"
    assert tuple(error["loc"]) == (*path, "unexpected")


@pytest.mark.parametrize("armies", [[], [{"name": "Clone Trooper", "count": 1}]])
def test_at_least_two_armies_are_required(armies: list[dict[str, Any]]) -> None:
    assert "two armies" in first_error({"armies": armies})["msg"]


@pytest.mark.parametrize(
    ("axis", "value"),
    [("x", -0.001), ("x", 10.001), ("y", -0.001), ("y", 10.001)],
)
def test_initial_position_outside_bounds_is_rejected_for_both_axes(
    axis: str, value: float
) -> None:
    error = first_error(with_value(("armies", 0, "initial_positions", 0, axis), value))

    assert f"armies.0.initial_positions.0.{axis}" in error["msg"]


@pytest.mark.parametrize("x", [0.0, 10.0])
@pytest.mark.parametrize("y", [0.0, 10.0])
def test_initial_position_exactly_on_bounds_is_accepted(x: float, y: float) -> None:
    data = with_value(("armies", 0, "initial_positions", 0), {"x": x, "y": y})

    bsm.BattleScenario.from_mapping(data)


@pytest.mark.parametrize("multiplier", [0.0, 1.0])
def test_hit_multiplier_endpoints_are_accepted(multiplier: float) -> None:
    bsm.BattleScenario.from_mapping(
        with_value(("rules", "covers", 0, "hit_multiplier"), multiplier)
    )


def test_capture_ticks_of_one_is_accepted() -> None:
    bsm.BattleScenario.from_mapping(
        with_value(("rules", "objectives", 0, "capture_ticks"), 1)
    )


# --- TOML file path -------------------------------------------------------------


def test_malformed_toml_is_rejected_before_running(tmp_path: Path) -> None:
    path = tmp_path / "broken.toml"
    path.write_text("armies = [ {name = ", encoding="utf-8")

    with pytest.raises(tomllib.TOMLDecodeError):
        bsm.BattleScenario.from_toml(path)


def test_invalid_toml_content_reports_the_location(tmp_path: Path) -> None:
    path = tmp_path / "invalid.toml"
    path.write_text(
        '[[armies]]\nname = "A"\ncount = 0\n[[armies]]\nname = "B"\ncount = 1\n',
        encoding="utf-8",
    )

    with pytest.raises(ValidationError) as error:
        bsm.BattleScenario.from_toml(path)

    assert tuple(error.value.errors()[0]["loc"]) == ("armies", 0, "count")


def test_relative_database_path_resolves_from_the_toml_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claim: a relative `database` is relative to the TOML file, not the cwd."""
    (tmp_path / "data").mkdir()
    shutil.copy(ROOT / "datasets" / "damage-demo.csv", tmp_path / "data" / "units.csv")
    (tmp_path / "scenario.toml").write_text(
        'database = "data/units.csv"\nbounds = [-3.0, 3.0, -3.0, 3.0]\n'
        '[[armies]]\nname = "Damage Demo Red"\ncount = 1\n'
        '[[armies]]\nname = "Damage Demo Blue"\ncount = 1\n',
        encoding="utf-8",
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    scenario = bsm.BattleScenario.from_toml(tmp_path / "scenario.toml")

    assert scenario.database == str((tmp_path / "data" / "units.csv").resolve())


# --- Hypothesis: acceptance sets written independently of the validator ----------

floats = st.one_of(
    st.floats(min_value=-1e6, max_value=1e6),
    st.sampled_from([math.nan, math.inf, -math.inf]),
)
PROPERTY = settings(max_examples=150, derandomize=True, deadline=None)


@PROPERTY
@given(st.lists(floats, min_size=4, max_size=4))
def test_bounds_accepted_iff_finite_and_strictly_ordered(bounds: list[float]) -> None:
    expected = (
        all(math.isfinite(value) for value in bounds)
        and bounds[0] < bounds[1]
        and bounds[2] < bounds[3]
    )
    data = base()
    data["bounds"] = bounds
    data["armies"][0].pop("initial_positions")

    try:
        bsm.BattleScenario.from_mapping(data)
        accepted = True
    except ValidationError:
        accepted = False

    assert accepted == expected


@PROPERTY
@given(st.lists(floats, min_size=0, max_size=6))
def test_doctrine_weights_accepted_iff_four_finite_non_negative_with_positive_sum(
    weights: list[float],
) -> None:
    expected = (
        len(weights) == 4
        and all(math.isfinite(value) and value >= 0 for value in weights)
        and sum(weights) > 0
    )

    try:
        bsm.ArmySpec.from_mapping(
            {"name": "Clone Trooper", "count": 1, "doctrine_weights": weights}
        )
        accepted = True
    except ValidationError:
        accepted = False

    assert accepted == expected


@PROPERTY
@given(
    st.one_of(
        st.booleans(),
        st.integers(-3, 3),
        st.floats(-3, 3),
        st.just(math.nan),
        st.text(max_size=3),
        st.none(),
    )
)
def test_count_accepted_iff_a_positive_python_int(value: object) -> None:
    expected = type(value) is int and value > 0

    try:
        bsm.ArmySpec.from_mapping({"name": "Clone Trooper", "count": value})
        accepted = True
    except ValidationError:
        accepted = False

    assert accepted == expected


@PROPERTY
@given(
    st.floats(-5, 15, allow_nan=False),
    st.floats(-5, 15, allow_nan=False),
)
def test_initial_position_accepted_iff_inside_bounds(x: float, y: float) -> None:
    data = base()
    data["bounds"] = [0.0, 10.0, 0.0, 10.0]
    data["armies"][0]["initial_positions"] = [{"x": x, "y": y}]
    expected = 0.0 <= x <= 10.0 and 0.0 <= y <= 10.0

    try:
        bsm.BattleScenario.from_mapping(copy.deepcopy(data))
        accepted = True
    except ValidationError:
        accepted = False

    assert accepted == expected


# --- accepted boundaries (the rejecting side is in REJECTED_FIELDS) ---------------


def test_smallest_valid_values_are_accepted_and_kept() -> None:
    """Claim: the documented minimums are valid and stored unchanged: max_ticks and
    stalemate_ticks 1, seed 0, positive tiny tick_seconds and radii. Rejects a
    validator that is stricter than the documented constraints (e.g. gt=1).
    """
    data = base()
    data["seed"] = 0
    data["rules"]["max_ticks"] = 1
    data["rules"]["stalemate_ticks"] = 1
    data["rules"]["tick_seconds"] = 1e-9
    data["rules"]["covers"][0]["radius"] = 1e-9
    data["rules"]["objectives"][0]["radius"] = 1e-9

    scenario = bsm.BattleScenario.from_mapping(data)

    assert scenario.seed == 0
    assert scenario.rules.max_ticks == 1
    assert scenario.rules.stalemate_ticks == 1
    assert scenario.rules.tick_seconds == 1e-9
    assert scenario.rules.covers[0].radius == 1e-9
    assert scenario.rules.objectives[0].radius == 1e-9


# --- position_parameters: acceptance set written independently of the validator ---

SPECIAL = st.sampled_from([math.nan, math.inf, -math.inf])
PARAMETER = st.one_of(st.floats(min_value=-4, max_value=4), SPECIAL)


def parameters_are_valid(distribution: str, values: list[float]) -> bool:
    """Reference for the docs/current-spec.md Sampling table (written separately)."""
    if not all(math.isfinite(value) for value in values):
        return False
    n = len(values)
    if distribution == "beta":
        return n == 2 and values[0] > 0 and values[1] > 0
    if distribution == "binomial":
        return (
            n == 2
            and values[0] >= 0
            and values[0] == math.floor(values[0])
            and 0 <= values[1] <= 1
        )
    if distribution == "chisquare":
        return n == 1 and values[0] > 0
    if distribution == "exponential":
        return n <= 1 and all(value >= 0 for value in values)
    if distribution in {"laplace", "lognormal", "normal"}:
        return n <= 2 and (n < 2 or values[1] >= 0)
    if distribution == "uniform":
        low = values[0] if n >= 1 else 0.0
        high = values[1] if n == 2 else 1.0
        return n <= 2 and low <= high
    raise AssertionError(distribution)


@PROPERTY
@given(
    st.sampled_from(
        [
            "beta",
            "binomial",
            "chisquare",
            "exponential",
            "laplace",
            "lognormal",
            "normal",
            "uniform",
        ]
    ),
    st.lists(PARAMETER, min_size=0, max_size=3),
)
def test_position_parameters_accepted_iff_valid_for_the_distribution(
    distribution: str, values: list[float]
) -> None:
    data = base()
    data["armies"][1]["position_distribution"] = distribution
    data["armies"][1]["position_parameters"] = values

    try:
        bsm.BattleScenario.from_mapping(data)
        accepted = True
    except ValidationError:
        accepted = False

    assert accepted == parameters_are_valid(distribution, values)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_position_parameters_are_rejected_with_their_index(
    bad: float,
) -> None:
    error = first_error(with_value(("armies", 1, "position_parameters"), [0.0, bad]))

    assert tuple(error["loc"]) == ("armies", 1, "position_parameters", 1)


@PROPERTY
@given(
    st.sampled_from(
        [
            "beta",
            "binomial",
            "chisquare",
            "exponential",
            "laplace",
            "lognormal",
            "normal",
            "uniform",
        ]
    ),
    st.lists(PARAMETER, min_size=0, max_size=3),
)
def test_army_spec_python_api_applies_the_same_position_parameter_rules(
    distribution: str, values: list[float]
) -> None:
    """Claim: the Python `ArmySpec` constructor checks position_parameters exactly
    like the TOML boundary (docs/current-spec.md, Sampling table), so an invalid
    combination fails before the run instead of silently truncating (binomial
    n=2.5) or failing inside NumPy. Same independent reference as the TOML test.
    """
    try:
        bsm.ArmySpec(
            name="Clone Trooper",
            count=1,
            position_distribution=distribution,
            position_parameters=tuple(values),
        )
        accepted = True
    except ValueError:
        accepted = False

    assert accepted == parameters_are_valid(distribution, values)


def test_army_spec_rejects_a_fractional_binomial_trial_count() -> None:
    """Concrete case behind the property: NumPy silently truncates n=2.5."""
    with pytest.raises(ValueError, match="binomial"):
        bsm.ArmySpec(
            name="Clone Trooper",
            count=1,
            position_distribution="binomial",
            position_parameters=(2.5, 0.5),
        )


@pytest.mark.parametrize(
    ("distribution", "parameters"),
    [("beta", (2.0, 5.0)), ("binomial", (10.0, 0.5)), ("chisquare", (3.0,))],
)
def test_army_spec_accepts_valid_arguments_for_the_distributions_that_need_them(
    distribution: str, parameters: tuple[float, ...]
) -> None:
    """The property test above rarely draws valid beta/binomial arguments, so the
    acceptance side is pinned here. Non-goal: `ArmySpec` accepts `True` as a number
    (a Python bool is an int); bool/number confusion is rejected only at the
    external TOML/mapping boundary (docs/implementation-rules.md).
    """
    spec = bsm.ArmySpec(
        name="Clone Trooper",
        count=1,
        position_distribution=distribution,
        position_parameters=parameters,
    )

    assert spec.position_parameters == parameters
