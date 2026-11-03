"""Detection tests for validate_results (docs/current-spec.md, validate_results).

Claim: each documented problem code is reported for a hand-corrupted result, and a
clean result set reports nothing. Corruptions are written by hand on top of one real
result; expected codes come from the function's documented contract. Non-goal:
the dataset export itself.
"""

from __future__ import annotations

import dataclasses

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


def test_negative_or_non_finite_state_is_reported() -> None:
    result = _result()
    for bad in (-1.0, float("nan"), float("inf")):
        team = dataclasses.replace(result.teams[0], remaining_hp=bad)
        corrupted = dataclasses.replace(result, teams=(team, *result.teams[1:]))

        assert _codes([corrupted]) == ["invalid_numeric_state"], bad


def test_survivor_count_outside_bounds_is_reported() -> None:
    result = _result()
    for bad in (-1, result.teams[0].initial_units + 1):
        team = dataclasses.replace(result.teams[0], remaining_units=bad)
        corrupted = dataclasses.replace(result, teams=(team, *result.teams[1:]))

        assert _codes([corrupted]) == ["invalid_survivor_count"], bad


def test_values_exactly_on_the_boundaries_are_valid() -> None:
    """Claim: 0 survivors, all survivors and zero-valued measurements are legal, so
    the detectors are not stricter than the documented bounds.
    """
    result = _result()
    team = result.teams[0]
    for remaining in (0, team.initial_units):
        edge = dataclasses.replace(
            team,
            remaining_units=remaining,
            remaining_hp=0.0,
            remaining_armor=0.0,
            damage_dealt=0.0,
            damage_received=0.0,
            movement=0.0,
        )
        edge_result = dataclasses.replace(result, teams=(edge, *result.teams[1:]))

        assert _codes([edge_result]) == [], remaining
