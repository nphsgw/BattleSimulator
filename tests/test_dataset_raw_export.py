"""Raw dataset export: restoring, asymmetry, order neutrality, resolved inputs.

Basis: docs/dataset-contract.md (Raw Inputs, Sidecar Files) and the acceptance
criteria in docs/dataset-raw-export-design.md. Expected values come from hand-computable
micro scenarios (a normal distribution with scale 0 places a unit exactly at its mean),
literals from the contract, or independent code (hashlib, zipfile).
Non-goals: feature design, and whether any output is realistic.
"""

import hashlib
import io
import json
import math
import warnings
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

import battlesim as bsm
from battlesim.dataset import read_table


def _stats(
    name: str, allegiance: str, team_id: int, *, hp: float = 50.0
) -> bsm.UnitStats:
    return bsm.UnitStats(
        name=name,
        allegiance=allegiance,
        team_id=team_id,
        hp=hp,
        armor=1.0,
        damage=5.0,
        accuracy=90.0,
        miss=10.0,
        movement_speed=1.0,
        range=2.0,
    )


def _duel(
    *,
    hp_a: float = 50.0,
    hp_b: float = 50.0,
    terrain: str | None = None,
    max_ticks: int = 5,
) -> bsm.BattleScenario:
    """Two units per side at fixed places; only combat randomness remains."""
    return bsm.BattleScenario(
        armies=(
            bsm.ArmySpec("alpha", 2, initial_positions=((1.5, 2.5), (1.5, 3.5))),
            bsm.ArmySpec("beta", 2, initial_positions=((2.5, 2.5), (2.5, 3.5))),
        ),
        units=(_stats("alpha", "A", 0, hp=hp_a), _stats("beta", "B", 1, hp=hp_b)),
        terrain=terrain,
        rules=bsm.BattleRules(max_ticks=max_ticks, line_of_sight=False),
    )


def _sampled_scenario(database: str | None = None) -> bsm.BattleScenario:
    """Sampled placement around the origin, so bounds expand depending on the seed."""
    return bsm.BattleScenario(
        armies=(bsm.ArmySpec("alpha", 6), bsm.ArmySpec("beta", 6)),
        database=database,
        units=(
            None
            if database is not None
            else (_stats("alpha", "A", 0), _stats("beta", "B", 1))
        ),
        terrain="contour",
        rules=bsm.BattleRules(max_ticks=6),
    )


def _result(scenario: bsm.BattleScenario, seed: int = 0) -> bsm.BattleResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = scenario.run(seed=seed).result_
    assert result is not None
    return result


def _input(result: bsm.BattleResult) -> bsm.TrialInput:
    assert result.trial_input is not None
    return result.trial_input


def _terrain(table: Path, trial_id: str) -> np.ndarray:
    with np.load(f"{table}.terrain.npz", allow_pickle=False) as archive:
        return cast(np.ndarray, archive[trial_id])


# --- restoring ------------------------------------------------------------------


@pytest.mark.parametrize("filename", ["t.csv", "t.jsonl", "t.parquet"])
def test_row_restores_the_same_trial_without_the_database_file(
    tmp_path: Path, filename: str
) -> None:
    """Claim: scenario_json + seed reproduce a run_batch trial from the file alone.

    The database CSV is deleted first, so stats must come from the row. Sampled
    placement with bounds expansion is the hard case: scenario_json must keep the
    configured bounds, or the restored run would start from different ones.
    Detects: storing expanded bounds; losing team IDs; depending on the database path.
    """
    database = tmp_path / "units.csv"
    pd.DataFrame(
        {
            "Name": ["Alpha", "Beta"],
            "Allegiance": ["A", "B"],
            "HP": [50, 40],
            "Armor": [1, 0],
            "Damage": [5, 6],
            "Accuracy": [90, 80],
            "Miss": [10, 5],
            "Movement Speed": [1, 1.5],
            "Range": [2, 3],
        }
    ).to_csv(database, index=False)
    table = tmp_path / filename
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        bsm.run_batch(
            [_sampled_scenario(str(database))], trials=3, seed=11, output=table
        )
    database.unlink()

    rows = pd.read_csv(table) if filename.endswith("csv") else None
    if rows is None:
        rows = (
            pd.read_parquet(table)
            if filename.endswith("parquet")
            else pd.read_json(
                table, orient="records", lines=True, dtype={"trial_id": str}
            )
        )
    assert len(rows) == 3
    for row in rows.to_dict("records"):
        assert row["replayable"]
        restored = _result(
            bsm.BattleScenario.from_mapping(json.loads(row["scenario_json"])),
            seed=int(row["seed"]),
        )
        restored_input = _input(restored)
        assert restored.trial_id == row["trial_id"]
        assert restored.scenario_id == row["scenario_id"]
        assert restored.ticks == row["ticks"]
        assert restored_input.scenario_json == row["scenario_json"]
        assert list(restored_input.bounds) == json.loads(row["resolved_bounds"])
        assert [unit.x for unit in restored_input.units] == [
            unit["x"] for unit in json.loads(row["initial_units"])
        ]
        assert [team.remaining_hp for team in restored.teams] == [
            team["remaining_hp"] for team in json.loads(row["team_results"])
        ]
        stored = _terrain(table, row["trial_id"])
        assert stored.dtype == np.float64
        np.testing.assert_array_equal(restored_input.terrain, stored)


@pytest.mark.parametrize("rows", [("X", "Y"), ("Y", "X"), ("X", "Z", "Y")])
def test_restoring_keeps_team_ids_from_database_row_order(
    tmp_path: Path, rows: tuple[str, ...]
) -> None:
    """Claim: DB row order sets team IDs, and scenario_json preserves those IDs.

    Expected IDs are the position of first appearance by hand: ("Y", "X") gives X=1,
    and an unused allegiance Z in the middle gives Y=2. IDs enter unit identities, so
    factorizing the restored table instead would change the trial.
    Detects: renumbering participating teams on restore; dropping team_id.
    """
    expected = {label: index for index, label in enumerate(rows)}
    database = tmp_path / "units.csv"
    pd.DataFrame(
        {
            "Name": [f"unit-{label.lower()}" for label in rows],
            "Allegiance": list(rows),
            "HP": 50.0,
            "Armor": 0.0,
            "Damage": 5.0,
            "Accuracy": 90.0,
            "Miss": 0.0,
            "Movement Speed": 1.0,
            "Range": 2.0,
        }
    ).to_csv(database, index=False)
    scenario = bsm.BattleScenario(
        armies=(
            bsm.ArmySpec("unit-x", 3, position_parameters=(4.0, 1.0)),
            bsm.ArmySpec("unit-y", 3, position_parameters=(6.0, 1.0)),
        ),
        database=str(database),
        rules=bsm.BattleRules(max_ticks=5),
    )
    result = _result(scenario, seed=2)
    payload = json.loads(_input(result).scenario_json)

    assert {unit["allegiance"]: unit["team_id"] for unit in payload["units"]} == {
        "X": expected["X"],
        "Y": expected["Y"],
    }
    restored = _result(bsm.BattleScenario.from_mapping(payload), seed=2)
    assert restored.trial_id == result.trial_id
    assert restored.teams == result.teams
    assert [unit.stable_id for unit in _input(restored).units] == [
        unit.stable_id for unit in _input(result).units
    ]


def test_database_row_order_that_changes_team_ids_changes_scenario_id(
    tmp_path: Path,
) -> None:
    """Contract: team_id is part of scenario_json because it changes results.

    Detects: omitting team_id, which would give two different battles one scenario_id.
    """

    def run(order: list[int]) -> bsm.BattleResult:
        database = tmp_path / f"units-{order[0]}.csv"
        pd.DataFrame(
            {
                "Name": ["alpha", "beta"],
                "Allegiance": ["A", "B"],
                "HP": 50.0,
                "Armor": 0.0,
                "Damage": 5.0,
                "Accuracy": 90.0,
                "Miss": 0.0,
                "Movement Speed": 1.0,
                "Range": 2.0,
            }
        ).iloc[order].to_csv(database, index=False)
        return _result(replace(_duel(), units=None, database=str(database)))

    assert run([0, 1]).scenario_id != run([1, 0]).scenario_id


# --- scenario_id ----------------------------------------------------------------


def test_scenario_id_does_not_change_when_seeds_expand_the_bounds() -> None:
    """Regression: scenario_id used expanded bounds, so seeds gave different IDs.

    Before the fix, 8 seeds of default placement gave 6 IDs. model-contract: the ID
    excludes the trial seed. The resolved bounds must still vary, or the scenario
    would not exercise the bug.
    """
    results = [_result(_sampled_scenario(), seed=seed) for seed in range(8)]

    assert len({result.scenario_id for result in results}) == 1
    assert len({_input(result).bounds for result in results}) > 1
    for result in results:
        assert json.loads(_input(result).scenario_json)["bounds"] == [0, 10, 0, 10]


def test_scenario_id_is_the_digest_of_scenario_json() -> None:
    """Contract: checked with hashlib, independently of the production helper."""
    result = _result(_duel())

    digest = hashlib.sha256(_input(result).scenario_json.encode()).hexdigest()
    assert digest == result.scenario_id


@pytest.mark.parametrize(
    "changed",
    [
        replace(_duel(), bounds=(0.0, 11.0, 0.0, 10.0)),
        replace(_duel(), terrain="grid"),
        replace(_duel(), terrain_resolution=0.2),
        replace(_duel(), rules=replace(_duel().rules, max_ticks=6)),
        replace(_duel(), rules=replace(_duel().rules, simultaneous=False)),
        replace(_duel(), rules=replace(_duel().rules, collision=False)),
        replace(
            _duel(),
            rules=replace(_duel().rules, covers=(bsm.CoverZone(1.0, 1.0, 1.0),)),
        ),
        replace(
            _duel(),
            rules=replace(
                _duel().rules, objectives=(bsm.ObjectiveZone(1.0, 1.0, 1.0, 3),)
            ),
        ),
        _duel(hp_a=51.0),
    ],
)
def test_every_scenario_input_reaches_scenario_id(
    changed: bsm.BattleScenario,
) -> None:
    """Detects: a field missing from scenario_json, which would lose that input.

    `simultaneous` was missing from the previous ID payload.
    """
    assert _result(changed).scenario_id != _result(_duel()).scenario_id


# --- asymmetry ------------------------------------------------------------------


def test_swapping_hp_between_teams_gives_different_readable_inputs() -> None:
    """Regression: `mean_hp` was 125.0 for both, with opposite winners (design doc).

    Expected values are the literals given to the two scenarios.
    """
    results = [_result(_duel(hp_a=200.0, hp_b=50.0, max_ticks=100))]
    results.append(_result(_duel(hp_a=50.0, hp_b=200.0, max_ticks=100)))
    records = [bsm.result_to_record(result) for result in results]

    assert not [name for name in records[0] if name.startswith("input_")]
    assert "scenario_features" not in records[0]
    assert records[0]["scenario_json"] != records[1]["scenario_json"]
    hp_by_team = [
        {
            unit["team_id"]: unit["hp"]
            for unit in json.loads(str(record["scenario_json"]))["units"]
        }
        for record in records
    ]
    assert hp_by_team == [{0: 200.0, 1: 50.0}, {0: 50.0, 1: 200.0}]
    assert json.loads(str(records[0]["winner_team_ids"])) == [0]
    assert json.loads(str(records[1]["winner_team_ids"])) == [1]


# --- order neutrality -----------------------------------------------------------


def test_composite_registration_order_does_not_change_any_export(
    tmp_path: Path,
) -> None:
    """Claim: exported inputs and outputs, including their order, ignore registration.

    Compares written bytes of the table and of every array. Includes two groups of
    the same unit that differ only in AI, whose identities need the canonical order.
    Detects: units or armies in array order; bounds or terrain differing by order.
    """
    armies = (
        bsm.ArmySpec("alpha", 3, position_parameters=(3.0, 1.0)),
        bsm.ArmySpec("alpha", 2, position_parameters=(3.0, 1.0), init_ai="weakest"),
        bsm.ArmySpec("beta", 3, position_parameters=(6.0, 1.0)),
    )
    base = replace(_sampled_scenario(), armies=armies)
    forward = _result(base, seed=4)
    backward = _result(replace(base, armies=armies[::-1]), seed=4)

    first = bsm.export_results([forward], tmp_path / "forward.csv")
    second = bsm.export_results([backward], tmp_path / "backward.csv")

    pd.testing.assert_frame_equal(first, second)
    assert (tmp_path / "forward.csv").read_bytes() == (
        tmp_path / "backward.csv"
    ).read_bytes()
    stable_ids = [
        unit["stable_id"] for unit in json.loads(str(first.loc[0, "initial_units"]))
    ]
    assert stable_ids == sorted(stable_ids)
    np.testing.assert_array_equal(
        _terrain(tmp_path / "forward.csv", forward.trial_id),
        _terrain(tmp_path / "backward.csv", backward.trial_id),
    )


# --- resolved inputs ------------------------------------------------------------


def test_explicit_positions_are_stored_by_stable_id_with_hand_computed_ids() -> None:
    """Contract: identity is sha256("team:unit:ordinal"), first 8 bytes little-endian.

    Positions are exactly representable in float32, so they survive unchanged.
    """

    def stable_id(text: str) -> int:
        return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")

    expected = sorted(
        (
            (stable_id("0:alpha:0"), 0, "alpha", 1.5, 2.5),
            (stable_id("0:alpha:1"), 0, "alpha", 1.5, 3.5),
            (stable_id("1:beta:0"), 1, "beta", 2.5, 2.5),
            (stable_id("1:beta:1"), 1, "beta", 2.5, 3.5),
        )
    )

    units = _input(_result(_duel())).units

    assert [
        (unit.stable_id, unit.team_id, unit.unit, unit.x, unit.y) for unit in units
    ] == expected


def test_expansion_is_visible_in_resolved_bounds_and_terrain_shape() -> None:
    """Hand calculation: normal(-2.5, scale 0) places every unit at (-2.5, -2.5).

    floor(-2.5) = -3 expands (0, 10, 0, 10) to (-3, 10, -3, 10). Flat terrain is zeros
    of int(13 / 0.1) = 130 cells per axis. The stored x is -2.5, not a re-sampled value.
    """
    scenario = replace(
        _duel(),
        armies=(
            bsm.ArmySpec("alpha", 1, position_parameters=(-2.5, 0.0)),
            bsm.ArmySpec("beta", 1, position_parameters=(-2.5, 0.0)),
        ),
    )

    trial_input = _input(_result(scenario))

    assert trial_input.bounds == (-3.0, 10.0, -3.0, 10.0)
    assert json.loads(trial_input.scenario_json)["bounds"] == [0, 10, 0, 10]
    assert {(unit.x, unit.y) for unit in trial_input.units} == {(-2.5, -2.5)}
    assert trial_input.terrain.shape == (130, 130)
    assert not trial_input.terrain.any()


def test_stored_inputs_match_what_the_battle_actually_used() -> None:
    """Claim: positions and terrain are those of the run, for sampled placement.

    `M_` holds the state before the first tick and is built before the input is
    captured, and `T_.Z_` is the array the kernel read.
    Detects: capturing terrain from another stream; capturing post-battle positions.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        battle = _sampled_scenario().run(seed=8)
    assert battle.result_ is not None and battle.M_ is not None
    trial_input = _input(battle.result_)
    matrix = battle.M_

    by_id = {int(row["stable_id"]): row for row in matrix}
    assert len(trial_input.units) == 12
    for unit in trial_input.units:
        assert unit.x == float(by_id[unit.stable_id]["x"])
        assert unit.y == float(by_id[unit.stable_id]["y"])
        assert unit.team_id == int(by_id[unit.stable_id]["team"])
    np.testing.assert_array_equal(trial_input.terrain, battle.T_.Z_)
    assert trial_input.bounds == battle.bounds_


def test_simulate_k_records_each_trials_inputs_and_shares_fixed_terrain() -> None:
    """Claim: with placement randomized, each trial keeps its own positions.

    Fixed terrain is one array across trials (memory), and rows are not replayable,
    because simulate_k mixes root and trial seeds (dataset contract).
    Detects: all trials reporting the first or last placement.
    """
    battle = bsm.Battle(
        {
            "Name": ["alpha", "beta"],
            "Allegiance": ["A", "B"],
            "HP": [50.0, 50.0],
            "Armor": [0.0, 0.0],
            "Damage": [5.0, 5.0],
            "Accuracy": [90.0, 90.0],
            "Miss": [0.0, 0.0],
            "Movement Speed": [1.0, 1.0],
            "Range": [2.0, 2.0],
        },
        use_tqdm=False,
        rules=bsm.BattleRules(max_ticks=3),
    )
    battle.create_army(
        [
            bsm.Composite("alpha", 2, bsm.Sampling("uniform", 1.0, 4.0)),
            bsm.Composite("beta", 2, bsm.Sampling("uniform", 6.0, 9.0)),
        ]
    )
    battle.apply_terrain("contour")
    battle.simulate_k(3, seed=1, randomize=("placement", "combat"))

    inputs = [_input(result) for result in battle.results_]

    assert len({tuple(unit.x for unit in item.units) for item in inputs}) == 3
    assert inputs[0].terrain.base is inputs[1].terrain.base
    assert not any(item.replayable for item in inputs)


def test_stored_terrain_cannot_be_changed_through_the_result() -> None:
    terrain = _input(_result(_duel(terrain="contour"))).terrain

    with pytest.raises(ValueError):
        terrain[0, 0] = 1.0


def test_trial_input_stays_out_of_serialization_and_equality() -> None:
    """Contract: result schema stays 1.0, so to_dict() and == ignore trial_input."""
    result = _result(_duel())

    assert "trial_input" not in result.to_dict()
    assert replace(result, trial_input=None) == result


# --- replayable -----------------------------------------------------------------


class _FixedSampler:
    def sample(self, n: int) -> np.ndarray:
        return np.full(n, 1.0)

    def __repr__(self) -> str:
        return "FixedSampler()"


def _direct_battle(
    alpha_sampler: Any, beta_sampler: Any, bounds: tuple[float, ...] = (0, 10, 0, 10)
) -> bsm.Battle:
    battle = bsm.Battle(
        {
            "Name": ["alpha", "beta"],
            "Allegiance": ["A", "B"],
            "HP": [50.0, 50.0],
            "Armor": [0.0, 0.0],
            "Damage": [5.0, 5.0],
            "Accuracy": [90.0, 90.0],
            "Miss": [0.0, 0.0],
            "Movement Speed": [1.0, 1.0],
            "Range": [2.0, 2.0],
        },
        bounds=cast(Any, bounds),
        use_tqdm=False,
        rules=bsm.BattleRules(max_ticks=3),
    )
    battle.create_army(
        [
            bsm.Composite("alpha", 1, alpha_sampler),
            bsm.Composite("beta", 1, beta_sampler),
        ]
    )
    return battle


def test_custom_sampler_is_recorded_but_not_replayable() -> None:
    """Contract: custom samplers appear as position_sampler and cannot be restored."""
    battle = _direct_battle(_FixedSampler(), bsm.Sampling("normal", 6.0, 0.0))
    battle.simulate(seed=1)
    assert battle.result_ is not None
    trial_input = _input(battle.result_)
    payload = json.loads(trial_input.scenario_json)

    assert not trial_input.replayable
    alpha = next(army for army in payload["armies"] if army["name"] == "alpha")
    assert alpha["position_sampler"] == "FixedSampler()"
    assert "position_distribution" not in alpha
    with pytest.raises(ValidationError):
        bsm.BattleScenario.from_mapping(payload)


def test_replayable_row_from_a_direct_battle_really_replays() -> None:
    """Detects: `replayable` claiming more than from_mapping + run can deliver."""
    battle = _direct_battle(
        bsm.Sampling("normal", 3.0, 1.0), bsm.Sampling("normal", 6.0, 1.0)
    )
    battle.apply_terrain("grid")
    battle.simulate(seed=5)
    assert battle.result_ is not None
    trial_input = _input(battle.result_)

    assert trial_input.replayable
    restored = _result(
        bsm.BattleScenario.from_mapping(json.loads(trial_input.scenario_json)), seed=5
    )
    assert restored.trial_id == battle.result_.trial_id
    assert restored.teams == battle.result_.teams


def test_integer_sampler_arguments_are_not_claimed_replayable() -> None:
    """Group-order ties use repr(), which differs after normalizing 1 to 1.0."""
    battle = _direct_battle(bsm.Sampling("normal", 3, 1), bsm.Sampling("normal", 6, 1))
    battle.simulate(seed=5)
    assert battle.result_ is not None

    assert not _input(battle.result_).replayable


def test_repeated_simulate_after_expansion_is_not_replayable() -> None:
    """The second run starts from widened bounds, which a fresh run would not."""
    battle = _direct_battle(
        bsm.Sampling("normal", -2.5, 0.0), bsm.Sampling("normal", 6.0, 0.0)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        battle.simulate(seed=5)
        assert battle.result_ is not None
        first = _input(battle.result_)
        battle.simulate(seed=5)
    assert battle.result_ is not None
    second = _input(battle.result_)

    assert first.replayable
    assert not second.replayable
    assert second.scenario_json == first.scenario_json


def test_set_bounds_after_expansion_becomes_the_configured_bounds() -> None:
    """Detects: scenario_id keeping stale pre-expansion bounds after a user change."""
    battle = _direct_battle(
        bsm.Sampling("normal", -2.5, 0.0), bsm.Sampling("normal", 6.0, 0.0)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        battle.simulate(seed=5)
        battle.set_bounds((-4.0, 12.0, -4.0, 12.0))
        battle.simulate(seed=5)
    assert battle.result_ is not None

    payload = json.loads(_input(battle.result_).scenario_json)
    assert payload["bounds"] == [-4, 12, -4, 12]
    assert _input(battle.result_).replayable


def test_set_bounds_to_the_expanded_values_makes_them_the_configured_bounds() -> None:
    """An explicit choice is configuration even when it equals the expansion."""
    battle = _direct_battle(
        bsm.Sampling("normal", -2.5, 0.0), bsm.Sampling("normal", 6.0, 0.0)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        battle.simulate(seed=5)
    assert battle.bounds_ == (-3.0, 10.0, -3.0, 10.0)

    battle.set_bounds((-3.0, 10.0, -3.0, 10.0))
    battle.simulate(seed=5)

    assert battle.result_ is not None
    payload = json.loads(_input(battle.result_).scenario_json)
    assert payload["bounds"] == [-3, 10, -3, 10]


# --- sidecars and events --------------------------------------------------------


def test_results_without_inputs_or_with_duplicates_are_refused(tmp_path: Path) -> None:
    """Contract: nothing is written, so a refused export leaves no partial dataset."""
    result = _result(_duel())
    table = tmp_path / "t.csv"

    with pytest.raises(ValueError, match="no trial_input"):
        bsm.export_results([replace(result, trial_input=None)], table)
    with pytest.raises(ValueError, match="no trial_input"):
        bsm.result_to_record(replace(result, trial_input=None))
    with pytest.raises(ValueError, match="more than once"):
        bsm.export_results([result, result], table)
    with pytest.raises(ValueError, match=r"\.csv, \.jsonl"):
        bsm.export_results([result], tmp_path / "t.txt")

    assert list(tmp_path.iterdir()) == []


def test_events_are_off_by_default_and_exact_when_requested(tmp_path: Path) -> None:
    """Contract: events.jsonl has the listed fields, in kernel order per trial.

    An objective gives metadata and None values in the same log.
    Detects: float32 values breaking JSON; dropped metadata; an always-on file.
    """
    base = _duel(max_ticks=4)
    scenario = replace(
        base,
        rules=replace(base.rules, objectives=(bsm.ObjectiveZone(0.0, 2.5, 1.6, 1),)),
    )
    result = _result(scenario)
    assert any(event.metadata for event in result.events)

    table = tmp_path / "off.csv"
    bsm.export_results([result], table)
    assert not Path(f"{table}.events.jsonl").exists()

    table = tmp_path / "on.csv"
    bsm.export_results([result], table, include_events=True)
    lines = Path(f"{table}.events.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(result.events) > 0
    for line, event in zip(lines, result.events, strict=True):
        assert json.loads(line) == {
            "trial_id": result.trial_id,
            "tick": event.tick,
            "kind": event.kind,
            "actor_id": event.actor_id,
            "target_id": event.target_id,
            "value": event.value,
            "metadata": event.metadata,
        }


def test_events_from_simulate_k_need_record_events(tmp_path: Path) -> None:
    """Contract: an unrecorded log must not export as an empty one."""
    battle = _direct_battle(
        bsm.Sampling("normal", 3.0, 0.0), bsm.Sampling("normal", 4.0, 0.0)
    )
    battle.simulate_k(2, seed=1)
    with pytest.raises(ValueError, match="record_events=True"):
        bsm.export_results(battle.results_, tmp_path / "t.csv", include_events=True)
    assert list(tmp_path.iterdir()) == []

    battle.simulate_k(2, seed=1, record_events=True)
    assert all(result.events for result in battle.results_)
    bsm.export_results(battle.results_, tmp_path / "t.csv", include_events=True)
    assert not bsm.validate_export(tmp_path / "t.csv")


def test_export_without_events_removes_a_stale_events_file(tmp_path: Path) -> None:
    table = tmp_path / "t.csv"
    bsm.export_results([_result(_duel())], table, include_events=True)

    bsm.export_results([_result(_duel())], table)

    assert not Path(f"{table}.events.jsonl").exists()


def _batch(table: Path, trials: int, *, include_events: bool = False) -> pd.DataFrame:
    return bsm.run_batch(
        [_duel(terrain="contour")],
        trials=trials,
        seed=3,
        output=table,
        include_events=include_events,
    )


def test_resume_keeps_existing_sidecars_and_adds_new_trials(tmp_path: Path) -> None:
    """Claim: resuming from 2 to 4 trials equals running 4 at once, sidecars included.

    Detects: a resume replacing the archive with only the new trials; duplicates.
    """
    resumed = tmp_path / "resumed.csv"
    _batch(resumed, 2, include_events=True)
    _batch(resumed, 4, include_events=True)
    whole = tmp_path / "whole.csv"
    _batch(whole, 4, include_events=True)

    assert resumed.read_bytes() == whole.read_bytes()
    assert not bsm.validate_export(resumed)
    with zipfile.ZipFile(f"{resumed}.terrain.npz") as stored:
        assert len(stored.namelist()) == 4
    trial_ids = pd.read_csv(whole, dtype={"trial_id": str})["trial_id"]
    for trial_id in trial_ids:
        np.testing.assert_array_equal(
            _terrain(resumed, trial_id), _terrain(whole, trial_id)
        )
    lines = sorted(Path(f"{resumed}.events.jsonl").read_text("utf-8").splitlines())
    assert lines == sorted(
        Path(f"{whole}.events.jsonl").read_text("utf-8").splitlines()
    )
    assert len(lines) == len(set(lines))


def test_resume_drops_arrays_left_by_an_interrupted_run(tmp_path: Path) -> None:
    """A crash between the sidecar and table writes leaves an array without a row."""
    table = tmp_path / "t.csv"
    _batch(table, 2)
    with zipfile.ZipFile(f"{table}.terrain.npz", "a") as stored:
        buffer = io.BytesIO()
        np.save(buffer, np.zeros((2, 2)))
        stored.writestr("interrupted.npy", buffer.getvalue())
    assert [issue.code for issue in bsm.validate_export(table)] == ["orphan_terrain"]

    _batch(table, 2)

    assert not bsm.validate_export(table)


@pytest.mark.parametrize(
    ("first_events", "second_events"), [(True, False), (False, True)]
)
def test_resume_refuses_a_different_events_choice(
    tmp_path: Path, first_events: bool, second_events: bool
) -> None:
    """Either way part of the rows would have no events, or the file would go stale."""
    table = tmp_path / "t.csv"
    _batch(table, 1, include_events=first_events)

    with pytest.raises(ValueError, match="include_events"):
        _batch(table, 2, include_events=second_events)


def test_resume_refuses_a_missing_archive_and_a_missing_array(tmp_path: Path) -> None:
    table = tmp_path / "t.csv"
    _batch(table, 2)
    archive = Path(f"{table}.terrain.npz")
    content = archive.read_bytes()

    archive.unlink()
    with pytest.raises(ValueError, match="does not exist"):
        _batch(table, 2)

    with zipfile.ZipFile(io.BytesIO(content)) as stored:
        names = stored.namelist()
        with zipfile.ZipFile(archive, "w") as partial:
            partial.writestr(names[0], stored.read(names[0]))
    with pytest.raises(ValueError, match="1 row"):
        _batch(table, 2)


def test_resume_refuses_a_schema_1_table(tmp_path: Path) -> None:
    """Contract: schema 1.0 rows have no raw inputs and must not mix with 2.0."""
    table = tmp_path / "t.csv"
    _batch(table, 1)
    frame = pd.read_csv(table)
    frame["schema_version"] = "1.0"
    frame.to_csv(table, index=False)
    Path(f"{table}.terrain.npz").unlink()  # schema 1.0 never wrote one

    with pytest.raises(ValueError, match="refusing to mix"):
        _batch(table, 1)


def test_failed_batch_leaves_previous_sidecars_and_no_temporary_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The failure comes after a new trial has reached the temporary archive.

    Detects: replacing the archive or events file before the batch has succeeded.
    """
    table = tmp_path / "t.csv"
    _batch(table, 1, include_events=True)
    archive = Path(f"{table}.terrain.npz")
    events = Path(f"{table}.events.jsonl")
    before = (archive.read_bytes(), events.read_bytes())
    original_run = bsm.BattleScenario.run
    calls: list[int | None] = []

    def fail_on_third_trial(
        scenario: bsm.BattleScenario, *, seed: int | None = None
    ) -> bsm.Battle:
        calls.append(seed)
        if len(calls) == 3:
            raise RuntimeError("interrupted")
        return original_run(scenario, seed=seed)

    monkeypatch.setattr(bsm.BattleScenario, "run", fail_on_third_trial)
    with pytest.raises(RuntimeError, match="interrupted"):
        _batch(table, 3, include_events=True)

    assert (archive.read_bytes(), events.read_bytes()) == before
    assert not list(tmp_path.glob("*.tmp"))


# --- validate_export ------------------------------------------------------------


def _npy(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


def _exported(tmp_path: Path) -> tuple[Path, Path, list[str]]:
    table = tmp_path / "t.csv"
    frame = bsm.run_batch([_duel()], trials=2, seed=1, output=table)
    return table, Path(f"{table}.terrain.npz"), frame["trial_id"].tolist()


def _rewrite_archive(archive: Path, entries: dict[str, bytes]) -> None:
    with zipfile.ZipFile(archive, "w") as stored:
        for name, content in entries.items():
            stored.writestr(name, content)


def _codes(table: Path) -> list[tuple[str, str | None]]:
    issues = bsm.validate_export(table)
    return sorted(
        ((issue.code, issue.trial_id) for issue in issues),
        key=lambda item: (item[0], item[1] or ""),
    )


def test_clean_export_has_no_issue(tmp_path: Path) -> None:
    table, _archive, _ids = _exported(tmp_path)

    assert bsm.validate_export(table) == ()


def test_each_terrain_problem_is_reported_with_its_trial(tmp_path: Path) -> None:
    """Contract codes, on archives written by hand with zipfile."""
    table, archive, (first, second) = _exported(tmp_path)
    good = _npy(np.zeros((3, 3)))

    _rewrite_archive(archive, {f"{first}.npy": good})
    assert _codes(table) == [("missing_terrain", second)]

    _rewrite_archive(
        archive, {f"{first}.npy": good, f"{second}.npy": good, "extra.npy": good}
    )
    assert _codes(table) == [("orphan_terrain", "extra")]

    with zipfile.ZipFile(archive, "w") as stored:
        stored.writestr(f"{first}.npy", good)
        stored.writestr(f"{second}.npy", good)
        with pytest.warns(UserWarning, match="Duplicate name"):
            stored.writestr(f"{second}.npy", good)
    assert _codes(table) == [("duplicate_terrain", second)]

    archive.unlink()
    assert _codes(table) == [("missing_terrain_file", None)]


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros(3),
        np.zeros((2, 2, 2)),
        np.zeros((3, 3), dtype=np.float32),
        np.array([[0.0, math.nan]]),
        np.array([[0.0, math.inf]]),
    ],
)
def test_invalid_terrain_arrays_are_reported(tmp_path: Path, bad: np.ndarray) -> None:
    table, archive, (first, second) = _exported(tmp_path)
    _rewrite_archive(
        archive, {f"{first}.npy": _npy(np.zeros((2, 2))), f"{second}.npy": _npy(bad)}
    )

    assert _codes(table) == [("invalid_terrain", second)]


def test_unreadable_archive_and_entry_are_reported(tmp_path: Path) -> None:
    table, archive, (first, second) = _exported(tmp_path)
    _rewrite_archive(
        archive, {f"{first}.npy": _npy(np.zeros((2, 2))), f"{second}.npy": b"junk"}
    )
    assert _codes(table) == [("invalid_terrain", second)]

    archive.write_bytes(b"not a zip")
    assert [issue.code for issue in bsm.validate_export(table)] == ["invalid_terrain"]


def test_table_problems_are_reported(tmp_path: Path) -> None:
    """Every problem is reported: a duplicate row and an edited scenario_json."""
    table, _archive, (first, second) = _exported(tmp_path)
    frame = pd.read_csv(table, dtype={"trial_id": str, "scenario_id": str})
    edited = frame.copy()
    edited.loc[edited["trial_id"] == second, "scenario_json"] = "{}"
    pd.concat([edited, frame[frame["trial_id"] == first]]).to_csv(table, index=False)

    assert _codes(table) == [
        ("duplicate_trial", first),
        ("scenario_id_mismatch", second),
    ]


# --- input boundary for inline units --------------------------------------------


def _mapping(**changes: Any) -> dict[str, Any]:
    unit: dict[str, Any] = {
        "name": "alpha",
        "allegiance": "A",
        "team_id": 0,
        "hp": 50.0,
        "armor": 0.0,
        "damage": 5.0,
        "accuracy": 90.0,
        "miss": 0.0,
        "movement_speed": 1.0,
        "range": 2.0,
    }
    return {
        "armies": [{"name": "alpha", "count": 1}, {"name": "beta", "count": 1}],
        "units": [
            {**unit, **changes},
            {**unit, "name": "beta", "allegiance": "B", "team_id": 1},
        ],
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("team_id", -1),
        ("team_id", 256),
        ("team_id", True),
        ("team_id", 1.0),
        ("hp", 0.0),
        ("hp", math.nan),
        ("hp", math.inf),
        ("hp", True),
        ("armor", -0.5),
        ("damage", -0.5),
        ("accuracy", 100.5),
        ("accuracy", -0.5),
        ("miss", 100.5),
        ("miss", -0.5),
        ("movement_speed", -0.5),
        ("range", 0.0),
        ("attack_interval", 0.5),
        ("radius", 0.0),
        ("name", ""),
        ("allegiance", 1),
        ("cost", 1.0),
    ],
)
def test_invalid_unit_fields_are_rejected_at_their_location(
    field: str, value: object
) -> None:
    """AGENTS.md input rules: bounds match check_unit_file; no bool or int coercion."""
    with pytest.raises(ValidationError) as error:
        bsm.BattleScenario.from_mapping(_mapping(**{field: value}))

    assert error.value.errors()[0]["loc"][:3] == ("units", 0, field)


@pytest.mark.parametrize(
    "changes",
    [
        {"team_id": 255},
        {"armor": 0.0},
        {"damage": 0.0},
        {"accuracy": 100.0},
        {"accuracy": 0.0},
        {"miss": 100.0},
        {"movement_speed": 0.0},
        {"attack_interval": 1.0},
    ],
)
def test_boundary_unit_values_are_accepted(changes: dict[str, object]) -> None:
    scenario = bsm.BattleScenario.from_mapping(_mapping(**changes))

    assert scenario.units is not None


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"name": "BETA"}, "more than once"),
        ({"team_id": 1}, "conflict"),
        ({"allegiance": "B"}, "conflict"),
    ],
)
def test_inconsistent_unit_tables_are_rejected(
    changes: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        bsm.BattleScenario.from_mapping(_mapping(**changes))


def test_units_conflict_with_database_and_must_cover_armies() -> None:
    with pytest.raises(ValidationError, match="both database and units"):
        bsm.BattleScenario.from_mapping({**_mapping(), "database": "units.csv"})
    missing = _mapping()
    missing["armies"][1]["name"] = "gamma"
    with pytest.raises(ValidationError, match="not in units"):
        bsm.BattleScenario.from_mapping(missing)


def test_domain_scenario_applies_the_same_cross_field_checks() -> None:
    units = (_stats("alpha", "A", 0), _stats("beta", "B", 1))
    armies = _duel().armies

    with pytest.raises(ValueError, match="both database and units"):
        bsm.BattleScenario(armies=armies, units=units, database="units.csv")
    with pytest.raises(ValueError, match="conflict"):
        bsm.BattleScenario(
            armies=armies, units=(_stats("alpha", "A", 0), _stats("beta", "A", 1))
        )
    with pytest.raises(ValueError, match="not in units"):
        bsm.BattleScenario(armies=armies, units=units[:1])


# --- persistence, identity, and export validation regressions -------------------


def test_resume_preserves_exact_64bit_seeds_across_multiple_root_seeds(
    tmp_path: Path,
) -> None:
    """Contract (docs/dataset-contract.md): resuming must keep exact 64-bit integer seeds."""
    scenario = _duel(max_ticks=5)
    for root_seed in range(8):
        for suffix in (".csv", ".jsonl"):
            path = tmp_path / f"batch_{root_seed}{suffix}"
            bsm.run_batch([scenario], trials=1, seed=root_seed, output=path)
            resumed = bsm.run_batch(
                [scenario], trials=2, seed=root_seed, output=path, resume=True
            )
            assert bsm.validate_export(path) == ()
            reloaded = read_table(path)
            assert reloaded["seed"].dtype == np.uint64
            for row in resumed.to_dict(orient="records"):
                restored = bsm.BattleScenario.from_mapping(
                    json.loads(str(row["scenario_json"]))
                ).run(seed=int(row["seed"]))
                assert restored.result_ is not None
                assert restored.result_.trial_id == row["trial_id"]


def test_run_batch_seeds_ignore_army_unit_order_and_database_path(
    tmp_path: Path,
) -> None:
    """Contract (docs/dataset-contract.md): run_batch seeds depend only on scenario_id."""
    base = _duel(max_ticks=5)
    assert base.units is not None
    reordered = replace(base, armies=base.armies[::-1], units=base.units[::-1])
    first = bsm.run_batch([base], trials=2, seed=7)
    second = bsm.run_batch([reordered], trials=2, seed=7)
    assert list(first["seed"]) == list(second["seed"])
    assert list(first["trial_id"]) == list(second["trial_id"])

    db_a = tmp_path / "dir_a" / "units.csv"
    db_b = tmp_path / "dir_b" / "units.csv"
    db_a.parent.mkdir()
    db_b.parent.mkdir()
    table = pd.DataFrame(
        [
            {
                "Name": "alpha",
                "Allegiance": "A",
                "HP": 100.0,
                "Armor": 0.0,
                "Damage": 20.0,
                "Accuracy": 100.0,
                "Miss": 0.0,
                "Movement Speed": 1.0,
                "Range": 3.0,
                "Attack Interval": 1.0,
                "Radius": 0.1,
            },
            {
                "Name": "beta",
                "Allegiance": "B",
                "HP": 100.0,
                "Armor": 0.0,
                "Damage": 20.0,
                "Accuracy": 100.0,
                "Miss": 0.0,
                "Movement Speed": 1.0,
                "Range": 3.0,
                "Attack Interval": 1.0,
                "Radius": 0.1,
            },
        ]
    )
    table.to_csv(db_a, index=False)
    table.to_csv(db_b, index=False)
    from_a = bsm.run_batch(
        [bsm.BattleScenario(armies=base.armies, database=str(db_a), rules=base.rules)],
        trials=2,
        seed=7,
    )
    from_b = bsm.run_batch(
        [bsm.BattleScenario(armies=base.armies, database=str(db_b), rules=base.rules)],
        trials=2,
        seed=7,
    )
    assert list(from_a["seed"]) == list(from_b["seed"])
    assert list(from_a["trial_id"]) == list(from_b["trial_id"])


def test_python_api_integer_rule_values_restore_with_same_trial_id() -> None:
    """Contract (docs/dataset-contract.md): int rule values normalize to float and restore."""
    rules = bsm.BattleRules(
        tick_seconds=1,
        max_ticks=5,
        covers=(bsm.CoverZone(x=2, y=3, radius=1, hit_multiplier=1),),
        objectives=(bsm.ObjectiveZone(x=5, y=5, radius=1, capture_ticks=3),),
    )
    scenario = replace(_duel(max_ticks=5), rules=rules)
    result = _result(scenario, seed=4)
    trial_input = _input(result)
    assert trial_input.replayable is True
    restored = bsm.BattleScenario.from_mapping(
        json.loads(trial_input.scenario_json)
    ).run(seed=result.seed)
    assert restored.result_ is not None
    assert restored.result_.trial_id == result.trial_id


@pytest.mark.parametrize("bad_team_id", [-1, 256, 300, True])
def test_unit_stats_rejects_invalid_team_id(bad_team_id: int) -> None:
    """Contract (docs/current-spec.md): UnitStats validates team_id in [0, 255] without bool."""
    with pytest.raises(ValueError, match="team_id"):
        _stats("alpha", "A", bad_team_id)


def test_validate_export_reports_missing_table_and_missing_columns(
    tmp_path: Path,
) -> None:
    """Contract (docs/dataset-contract.md): validate_export reports invalid_table without raising."""
    bad_csv = tmp_path / "missing.csv"
    issues = bsm.validate_export(bad_csv)
    codes = {issue.code for issue in issues}
    assert "invalid_table" in codes
    assert "missing_terrain_file" in codes

    incomplete = tmp_path / "missing_col.jsonl"
    bsm.run_batch([_duel(max_ticks=5)], trials=1, seed=0, output=incomplete)
    row = json.loads(incomplete.read_text(encoding="utf-8").splitlines()[0])
    del row["resolved_bounds"]
    incomplete.write_text(json.dumps(row) + "\n", encoding="utf-8")
    col_issues = bsm.validate_export(incomplete)
    assert any(
        issue.code == "invalid_table" and "resolved_bounds" in issue.message
        for issue in col_issues
    )


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("schema_version", "1.0"),
        ("seed", 1.5),
        ("replayable", "yes"),
        ("termination_reason", "unknown_reason"),
        ("ticks", -1),
        ("survival_rate", 2.5),
        ("remaining_hp", -1.0),
        ("resolved_bounds", "[10,0,0,10]"),
        ("team_results", "not-json"),
    ],
)
def test_validate_export_reports_each_invalid_row_field_individually(
    tmp_path: Path, field: str, bad_value: object
) -> None:
    """Contract (docs/dataset-contract.md): every strict row check reports invalid_row."""
    valid_path = tmp_path / f"tampered_{field}.jsonl"
    bsm.run_batch([_duel(max_ticks=5)], trials=1, seed=0, output=valid_path)
    row = json.loads(valid_path.read_text(encoding="utf-8").splitlines()[0])
    row[field] = bad_value
    valid_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    issues = bsm.validate_export(valid_path)
    assert any(
        issue.code == "invalid_row" and issue.trial_id == row["trial_id"]
        for issue in issues
    )


def test_repeated_simulate_with_expanded_bounds_changes_trial_id() -> None:
    """Contract (docs/model-contract.md): trial_id includes resolved_bounds to avoid collisions."""
    scenario = replace(
        _sampled_scenario(),
        armies=(
            bsm.ArmySpec("alpha", 1, position_parameters=(-2.5, 0.0)),
            bsm.ArmySpec("beta", 1, position_parameters=(5.0, 0.0)),
        ),
        rules=bsm.BattleRules(max_ticks=5),
    )
    battle = scenario.build(seed=1)
    with pytest.warns(UserWarning, match="expanded"):
        battle.simulate(seed=1)
    first = battle.result_
    assert first is not None
    battle.T_.bounds_ = (-5.0, 10.0, -5.0, 10.0)
    battle.simulate(seed=1)
    second = battle.result_
    assert second is not None
    assert first.trial_id != second.trial_id


def test_allegiances_sorted_by_team_id_regardless_of_unit_order() -> None:
    """Contract (docs/dataset-contract.md): team order is ascending team_id, never input order."""
    units = (_stats("beta", "B", 1), _stats("alpha", "A", 0))
    scenario = replace(_duel(max_ticks=5), units=units)
    battle = scenario.build(seed=0)
    assert list(battle.allegiances_.index) == [0, 1]
    assert list(battle.allegiances_.values) == ["A", "B"]
