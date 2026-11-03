"""Detection tests for validate_results (docs/current-spec.md, validate_results).

Claim: each documented problem code is reported for a hand-corrupted result, and a
clean result set reports nothing. Corruptions are written by hand on top of one real
result; expected codes come from the function's documented contract. Non-goal:
the dataset export itself.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import battlesim as bsm
from battlesim.contracts import BattleResult
from battlesim.validation import validate_results


def _result() -> BattleResult:
    scenario = bsm.BattleScenario.from_mapping(
        {
            "armies": [
                {"name": "Clone Trooper", "count": 1},
                {"name": "B1 battledroid", "count": 1},
            ],
            "bounds": [-10.0, 10.0, -10.0, 10.0],
        }
    )
    result = scenario.run(seed=1).result_
    assert result is not None
    return result


def _codes(results: list[BattleResult]) -> list[str]:
    return [issue.code for issue in validate_results(results)]


def test_clean_results_report_no_issue() -> None:
    first = _result()
    second = dataclasses.replace(first, trial_id="other-trial")

    assert _codes([first, second]) == []


def test_mixed_rules_versions_are_reported() -> None:
    first = _result()
    second = dataclasses.replace(first, trial_id="t2", rules_version="0.9")

    assert _codes([first, second]) == ["mixed_versions"]


def test_mixed_result_schema_versions_are_reported() -> None:
    first = _result()
    second = dataclasses.replace(first, trial_id="t2", schema_version="0.9")

    assert _codes([first, second]) == ["mixed_versions"]


def test_duplicate_trial_id_is_reported() -> None:
    first = _result()

    assert _codes([first, first]) == ["duplicate_trial"]


def test_winner_absent_from_team_results_is_reported() -> None:
    corrupted = dataclasses.replace(_result(), winner_team_ids=(99,))

    assert _codes([corrupted]) == ["unknown_winner"]


def test_negative_or_non_finite_state_is_reported_for_every_measured_field() -> None:
    """Claim: a negative, NaN or infinite value in any one of the five measured
    team fields (remaining_hp, remaining_armor, damage_dealt, damage_received,
    movement) is reported as `invalid_numeric_state`. Each field is corrupted on its
    own, so a detector that silently skips one field is caught. The expected code
    comes from the documented contract. Non-goal: the other issue codes.
    """
    result = _result()
    fields = (
        "remaining_hp",
        "remaining_armor",
        "damage_dealt",
        "damage_received",
        "movement",
    )
    for field in fields:
        for bad in (-1.0, float("nan"), float("inf")):
            edit: dict[str, Any] = {field: bad}
            team = dataclasses.replace(result.teams[0], **edit)
            corrupted = dataclasses.replace(result, teams=(team, *result.teams[1:]))

            assert _codes([corrupted]) == ["invalid_numeric_state"], (field, bad)


def test_survivor_count_outside_bounds_is_reported() -> None:
    result = _result()
    for bad in (-1, result.teams[0].initial_units + 1):
        team = dataclasses.replace(result.teams[0], remaining_units=bad)
        corrupted = dataclasses.replace(result, teams=(team, *result.teams[1:]))

        assert _codes([corrupted]) == ["invalid_survivor_count"], bad


def test_boundary_values_are_valid_one_field_at_a_time() -> None:
    """Claim: 0 survivors, all survivors and zero-valued measurements are legal, so
    the detectors are not stricter than the documented bounds. Each boundary is
    changed on its own so the test does not pin any combination of fields as valid.
    """
    result = _result()
    team = result.teams[0]
    edits: list[dict[str, Any]] = [
        {"remaining_units": 0},
        {"remaining_units": team.initial_units},
        {"remaining_hp": 0.0},
        {"remaining_armor": 0.0},
        {"damage_dealt": 0.0},
        {"damage_received": 0.0},
        {"movement": 0.0},
    ]
    for edit in edits:
        edited = dataclasses.replace(team, **edit)
        edited_result = dataclasses.replace(result, teams=(edited, *result.teams[1:]))

        assert _codes([edited_result]) == [], edit
