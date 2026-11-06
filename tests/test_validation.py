"""Detection tests for validate_results (docs/current-spec.md, validate_results).

Claim: each documented problem code is reported for a hand-corrupted result, and a
clean result set reports nothing. Corruptions are written by hand on top of one real
result; expected codes come from the function's documented contract. Non-goal:
the dataset export itself.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections import Counter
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


def _with_team(result: BattleResult, index: int, **edit: Any) -> BattleResult:
    teams = list(result.teams)
    teams[index] = dataclasses.replace(teams[index], **edit)
    return dataclasses.replace(result, teams=tuple(teams))


def _codes(results: list[BattleResult]) -> list[str]:
    return [issue.code for issue in validate_results(results)]


def _pairs(results: list[BattleResult]) -> Counter[tuple[str, str | None]]:
    return Counter((issue.code, issue.trial_id) for issue in validate_results(results))


def test_clean_results_report_no_issue() -> None:
    first = _result()
    second = dataclasses.replace(first, trial_id="other-trial")

    assert _codes([first, second]) == []


def test_real_simulator_results_report_no_issue() -> None:
    """Claim: results the simulator really produces are not flagged, so the detectors
    are not stricter than its output (docs/current-spec.md, validate_results).
    Fixed set: four scenarios x seeds 0, 1, 2. The coverage asserts keep this from
    passing vacuously: the batch must reach both termination reasons, a ratio that is
    None, zero and positive, dispersion and movement that are zero and positive, and
    both wiped-out and untouched teams. Non-goals: whether the values are correct,
    any scenario outside this set, and positive high-ground, cover or objective ticks,
    which stay 0 here (no terrain or objective).
    """
    results: list[BattleResult] = []
    for max_ticks, clones, droids in ((1, 3, 3), (5, 3, 3), (500, 3, 3), (500, 6, 2)):
        scenario = bsm.BattleScenario.from_mapping(
            {
                "armies": [
                    {"name": "Clone Trooper", "count": clones},
                    {"name": "B1 battledroid", "count": droids},
                ],
                "bounds": [-10.0, 10.0, -10.0, 10.0],
                "rules": {"max_ticks": max_ticks},
            }
        )
        for seed in (0, 1, 2):
            result = scenario.run(seed=seed).result_
            assert result is not None
            results.append(result)

    teams = [team for result in results for team in result.teams]
    ratios = [team.force_exchange_ratio for team in teams]
    positive_ratios = [ratio for ratio in ratios if ratio is not None and ratio > 0]
    dispersions = [team.spatial_dispersion for team in teams]
    assert {result.termination_reason for result in results} == {
        bsm.TerminationReason.TIMEOUT,
        bsm.TerminationReason.ELIMINATION,
    }
    assert None in ratios and 0.0 in ratios and positive_ratios
    assert 0.0 in dispersions and max(dispersions) > 0
    movements = [team.movement for team in teams]
    assert 0.0 in movements and max(movements) > 0
    assert any(team.remaining_units == 0 for team in teams)
    assert any(team.remaining_units == team.initial_units for team in teams)

    assert validate_results(results) == ()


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
    """Claim: any winner absent from the team results is reported, also next to a
    known winner and in either position, while zero or more known winners are legal
    (docs/current-spec.md, BattleResult). The fixture's team IDs are 0 and 1.
    """
    result = _result()
    for bad in ((99,), (0, 99), (99, 0)):
        corrupted = dataclasses.replace(result, winner_team_ids=bad)

        assert _codes([corrupted]) == ["unknown_winner"], bad
    for ok in ((), (0,), (0, 1)):
        assert _codes([dataclasses.replace(result, winner_team_ids=ok)]) == [], ok


def test_issue_carries_trial_id_of_the_offending_result_only() -> None:
    """Claim: a per-result issue names the trial_id of the result that has the
    problem, so a bad trial in a batch can be traced (docs/current-spec.md,
    validate_results). `mixed_versions` spans results and has trial_id None.
    Only the middle of three results is corrupted, once for each single-result code,
    so reporting the first or last trial_id, or none, fails for that code.
    Non-goal: message wording.
    """
    base = _result()
    first = dataclasses.replace(base, trial_id="t-first")
    last = dataclasses.replace(base, trial_id="t-last")
    corrupted_by_code = {
        "invalid_numeric_state": _with_team(base, 0, remaining_hp=-1.0),
        "unknown_winner": dataclasses.replace(base, winner_team_ids=(99,)),
        "invalid_survivor_count": _with_team(base, 0, remaining_units=-1),
    }
    for code, corrupted in corrupted_by_code.items():
        middle = dataclasses.replace(corrupted, trial_id="t-middle")

        issues = validate_results([first, middle, last])

        assert [(i.code, i.trial_id) for i in issues] == [(code, "t-middle")]

    mixed = validate_results([first, dataclasses.replace(last, rules_version="0.9")])
    assert [(i.code, i.trial_id) for i in mixed] == [("mixed_versions", None)]

    repeated = dataclasses.replace(base, trial_id="t-repeated")
    duplicate = validate_results([first, repeated, repeated, last])
    assert [(i.code, i.trial_id) for i in duplicate] == [
        ("duplicate_trial", "t-repeated")
    ]


def test_every_problem_is_reported_without_stopping_at_the_first() -> None:
    """Claim: validate_results reports all problems, in no specified order
    (docs/current-spec.md, validate_results). Each input holds exactly two hand-made
    problems, so a detector that stops at the first issue, team or result, or that
    lets one problem hide another, reports one and fails. Issues are compared as a
    multiset because the order is unspecified. Non-goal: message wording.
    """
    base = _result()
    a = dataclasses.replace(base, trial_id="t-a")
    b = dataclasses.replace(base, trial_id="t-b")
    numeric = ("invalid_numeric_state", "t-a")
    bad_a = _with_team(a, 0, remaining_hp=-1.0)

    both_teams = _with_team(bad_a, 1, remaining_hp=-1.0)
    assert _pairs([both_teams]) == Counter({numeric: 2})

    bad_b = _with_team(b, 0, remaining_hp=-1.0)
    assert _pairs([bad_a, bad_b]) == Counter(
        {numeric: 1, ("invalid_numeric_state", "t-b"): 1}
    )

    same_team = _with_team(a, 0, remaining_hp=-1.0, remaining_units=-1)
    assert _pairs([same_team]) == Counter(
        {numeric: 1, ("invalid_survivor_count", "t-a"): 1}
    )

    other_version = dataclasses.replace(b, rules_version="0.9")
    assert _pairs([bad_a, other_version]) == Counter(
        {numeric: 1, ("mixed_versions", None): 1}
    )


def test_all_issue_codes_are_reported_in_every_input_order() -> None:
    """Claim: the multiset of issues does not depend on input order, and problems do
    not hide each other across codes (docs/current-spec.md, validate_results). The
    batch of five is checked in all 120 orders, so the duplicates are adjacent or
    apart and the odd version sits at every position. The expected counts are written
    by hand from the corruptions: a repeated trial with a numeric problem, one trial
    with numeric, survivor and winner problems on both teams, and one other version.
    Non-goal: the order of the issues, which is unspecified.
    """
    base = _result()
    clean = dataclasses.replace(base, trial_id="t-clean")
    repeated = dataclasses.replace(
        _with_team(base, 0, remaining_hp=-1.0), trial_id="t-repeated"
    )
    broken = dataclasses.replace(
        _with_team(
            _with_team(base, 0, remaining_hp=-1.0, remaining_units=-1),
            1,
            remaining_hp=-1.0,
            remaining_units=-1,
        ),
        trial_id="t-broken",
        winner_team_ids=(99,),
    )
    other_version = dataclasses.replace(base, trial_id="t-other", rules_version="0.9")
    expected = Counter(
        {
            ("mixed_versions", None): 1,
            ("duplicate_trial", "t-repeated"): 1,
            ("invalid_numeric_state", "t-repeated"): 2,
            ("invalid_numeric_state", "t-broken"): 2,
            ("invalid_survivor_count", "t-broken"): 2,
            ("unknown_winner", "t-broken"): 1,
        }
    )

    batch = (clean, repeated, repeated, broken, other_version)
    for order in itertools.permutations(batch):
        assert _pairs(list(order)) == expected, [item.trial_id for item in order]


def test_one_team_gets_one_numeric_issue_however_many_fields_are_bad() -> None:
    """Claim: `invalid_numeric_state` is reported at most once per team
    (docs/current-spec.md, validate_results), so a measured field, the ratio and a
    count all broken on one team give one issue, not one per field.
    """
    corrupted = _with_team(
        _result(), 0, remaining_hp=-1.0, force_exchange_ratio=-1.0, shots=-1
    )

    assert _codes([corrupted]) == ["invalid_numeric_state"]


def test_negative_or_non_finite_state_is_reported_for_every_measured_field() -> None:
    """Claim: a negative, NaN or infinite value in any one of the six measured
    team fields (remaining_hp, remaining_armor, damage_dealt, damage_received,
    movement, spatial_dispersion) of any one team is reported as
    `invalid_numeric_state`. Each field of each team is corrupted on its own, so a
    detector that skips one field or only looks at the first team is caught. The
    negative float closest to 0 (-math.ulp(0.0)) pins the boundary from below, so any
    negative tolerance fails; 0.0 itself is in the boundary test.
    The field set and expected code come from docs/current-spec.md (validate_results).
    Non-goals: the other issue codes, and the ratio and count fields, which have
    their own tests below.
    """
    result = _result()
    assert len(result.teams) == 2
    fields = (
        "remaining_hp",
        "remaining_armor",
        "damage_dealt",
        "damage_received",
        "movement",
        "spatial_dispersion",
    )
    bad_values = (-1.0, -math.ulp(0.0), float("-inf"), float("nan"), float("inf"))
    for index in range(len(result.teams)):
        for field in fields:
            for bad in bad_values:
                corrupted = _with_team(result, index, **{field: bad})

                assert _codes([corrupted]) == ["invalid_numeric_state"], (
                    index,
                    field,
                    bad,
                )


def test_force_exchange_ratio_must_be_null_or_finite_non_negative() -> None:
    """Claim: force_exchange_ratio is valid when null or finite and >= 0, and is
    reported as `invalid_numeric_state` when negative, NaN or infinite
    (docs/current-spec.md, docs/dataset-contract.md: missing measurements are null).
    Each value is set on one team at a time. Non-goal: how the ratio is computed.
    """
    result = _result()
    for index in range(len(result.teams)):
        for ok in (None, 0.0, 2.5):
            assert _codes([_with_team(result, index, force_exchange_ratio=ok)]) == []
        for bad in (-1.0, -math.ulp(0.0), float("-inf"), float("nan"), float("inf")):
            corrupted = _with_team(result, index, force_exchange_ratio=bad)

            assert _codes([corrupted]) == ["invalid_numeric_state"], (index, bad)


def test_negative_integer_count_is_reported_for_every_count_field() -> None:
    """Claim: a negative shots, hits, kills, high_ground_ticks, cover_ticks or
    objective_ticks on any one team is reported as `invalid_numeric_state`, and 0 is
    legal (docs/current-spec.md). Non-goal: relations such as hits <= shots, which
    the docs say are not checked.
    """
    result = _result()
    counts = (
        "shots",
        "hits",
        "kills",
        "high_ground_ticks",
        "cover_ticks",
        "objective_ticks",
    )
    for index in range(len(result.teams)):
        for field in counts:
            assert _codes([_with_team(result, index, **{field: 0})]) == [], field
            corrupted = _with_team(result, index, **{field: -1})

            assert _codes([corrupted]) == ["invalid_numeric_state"], (index, field)


def test_survivor_count_outside_bounds_is_reported() -> None:
    result = _result()
    for index, team in enumerate(result.teams):
        for bad in (-1, team.initial_units + 1):
            corrupted = _with_team(result, index, remaining_units=bad)

            assert _codes([corrupted]) == ["invalid_survivor_count"], (index, bad)


def test_boundary_values_are_valid_one_field_at_a_time() -> None:
    """Claim: 0 survivors, all survivors and zero-valued measurements are legal, so
    the detectors are not stricter than the documented bounds. Each boundary is
    changed on its own, on each team in turn, so the test does not pin any
    combination of edits as valid.
    """
    result = _result()
    for index, team in enumerate(result.teams):
        edits: list[dict[str, Any]] = [
            {"remaining_units": 0},
            {"remaining_units": team.initial_units},
            {"remaining_hp": 0.0},
            {"remaining_armor": 0.0},
            {"damage_dealt": 0.0},
            {"damage_received": 0.0},
            {"movement": 0.0},
            {"spatial_dispersion": 0.0},
        ]
        for edit in edits:
            assert _codes([_with_team(result, index, **edit)]) == [], (index, edit)
