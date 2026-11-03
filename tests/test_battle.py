#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Sep 30 11:20:25 2019

@author: gparkes
"""

from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

# import local package
import battlesim as bsm

ROOT = (Path(__file__).parent / "../").resolve()


class _FixedSampling:
    def __init__(self, value: float):
        self.value = value

    def sample(self, n: int) -> np.ndarray:
        return np.full(n, self.value)


@pytest.fixture
def battle() -> bsm.Battle:
    """Generates a battle object."""
    return bsm.Battle(
        str(ROOT / "datasets/starwars-clonewars.csv"),
        bounds=(-10.0, 10.0, -10.0, 10.0),
    )


def test_battle_attributes(battle: bsm.Battle):
    """Tests basic attributes."""
    # battle object requires input file
    assert battle.M_ is None, "M_ should not be set"
    assert isinstance(battle.db_, pd.DataFrame), "db_ must be a pandas.dataframe"
    assert battle.sim_ is None, "sim_ not set yet"
    assert battle.bounds_ == (-10.0, 10.0, -10.0, 10.0)


@pytest.mark.parametrize(
    "composition",
    [
        "Hello",
        pd.DataFrame({"ho": [1, 2], "hi": [2, 3]}),
        ["Clone"],
        ["Clone", 2],
        [("Clone", 2)],
        [("Clone Trooper", "hello")],
        [("B1 battledroid", np.inf)],
    ],
)
def test_create_army_rejects_values_outside_composite_contract(
    battle: bsm.Battle, composition: object
):
    """Current-spec requires a list or tuple containing only Composites."""
    with pytest.raises(TypeError):
        battle.create_army(cast(Any, composition))


def test_create_army_preserves_valid_composition(battle: bsm.Battle):
    comp = [bsm.Composite("B1 battledroid", 10), bsm.Composite("Clone Trooper", 10)]
    battle.create_army(comp)

    assert battle.composition_ == comp
    assert battle.army_set_ == (("b1 battledroid", 10), ("clone trooper", 10))


def test_simulate_preserves_public_frame_and_result_contract(battle: bsm.Battle):
    """The change policy preserves frame output and exposes a structured result."""
    with pytest.raises(AttributeError):
        battle.simulate()

    comp = [bsm.Composite("B1 battledroid", 2), bsm.Composite("Clone Trooper", 2)]
    battle.create_army(comp)

    frames = battle.simulate()

    assert battle.sim_ is frames
    assert frames.ndim == 2
    assert frames.shape[1] == 4
    assert frames.dtype.names is not None
    assert {"x", "y", "hp", "armor", "team", "target"} <= set(frames.dtype.names)
    assert battle.result_ is not None
    assert battle.result_.seed == 0
    assert battle.result_.simulator_version == bsm.__version__


def test_battle_requires_army_before_accessing_composition(battle: bsm.Battle):
    with pytest.raises(AttributeError):
        _ = battle.composition_


def test_create_army_rejects_invalid_composite_values(battle: bsm.Battle):
    with pytest.raises(ValueError, match="at least one"):
        battle.create_army([])
    with pytest.raises(ValueError, match="at least 1"):
        battle.create_army([bsm.Composite("Clone Trooper", 0)])
    with pytest.raises(ValueError, match="not found"):
        battle.create_army([bsm.Composite("Unknown Unit", 1)])
    with pytest.raises(ValueError, match="unsupported decision_ai"):
        battle.create_army([bsm.Composite("Clone Trooper", 1, decision_ai="not-an-ai")])
    with pytest.raises(ValueError, match="unsupported init_ai"):
        battle.create_army([bsm.Composite("Clone Trooper", 1, init_ai="not-an-ai")])
    with pytest.raises(ValueError, match="unsupported rolling_ai"):
        battle.create_army([bsm.Composite("Clone Trooper", 1, rolling_ai="not-an-ai")])


def test_allegiances_only_contains_participating_teams():
    database = {
        "Name": ["A", "B", "C"],
        "Allegiance": ["Team A", "Team B", "Team C"],
        "HP": [10, 10, 10],
        "Armor": [0, 0, 0],
        "Damage": [1, 1, 1],
        "Accuracy": [0, 0, 0],
        "Miss": [0, 0, 0],
        "Movement Speed": [0.1, 0.1, 0.1],
        "Range": [1, 1, 1],
    }
    battle = bsm.Battle(
        database,
        bounds=(-10.0, 10.0, -10.0, 10.0),
        use_tqdm=False,
    )
    battle.create_army([bsm.Composite("B", 1), bsm.Composite("C", 1)])

    assert battle.allegiances_.to_dict() == {1: "Team B", 2: "Team C"}
    assert list(battle.simulate_k(1).columns) == ["Team B", "Team C"]


def test_create_army_invalidates_previous_simulation(battle: bsm.Battle):
    battle.create_army(
        [bsm.Composite("B1 battledroid", 1), bsm.Composite("Clone Trooper", 1)]
    )
    battle.simulate()

    battle.create_army(
        [bsm.Composite("B1 battledroid", 2), bsm.Composite("Clone Trooper", 2)]
    )

    assert battle.M_ is None
    assert battle.sim_ is None


def test_presim_preserves_configured_bounds_when_units_are_inside(battle: bsm.Battle):
    battle.T_.bounds_ = (0.0, 10.0, 0.0, 10.0)
    battle.create_army(
        [
            bsm.Composite("B1 battledroid", 1, pos_dist=_FixedSampling(2.0)),
            bsm.Composite("Clone Trooper", 1, pos_dist=_FixedSampling(8.0)),
        ]
    )

    battle._presim()

    assert battle.bounds_ == (0.0, 10.0, 0.0, 10.0)


def test_presim_expands_bounds_only_to_contain_outside_units(battle: bsm.Battle):
    battle.T_.bounds_ = (0.0, 10.0, 0.0, 10.0)
    battle.create_army(
        [
            bsm.Composite("B1 battledroid", 1, pos_dist=_FixedSampling(-2.0)),
            bsm.Composite("Clone Trooper", 1, pos_dist=_FixedSampling(12.0)),
        ]
    )

    with pytest.warns(UserWarning, match="bounds expanded"):
        battle._presim()

    assert battle.bounds_ == (-2.0, 12.0, -2.0, 12.0)


def test_init_ai_controls_initial_target_selection():
    """Claim: init_ai selects the initial target with the documented close_weak score
    (docs/simulation-rules.md: linear distance and durability normalised to 0..1,
    0.7 * distance + 0.3 * durability). Enemies at distance ~ 2, 2.8, 4 (x sqrt 2)
    with hp 100, 1, 100: normalised distance 0, 0.4, 1 and durability 1, 0, 1 give
    scores 0.3, 0.28, 1.0, so index 2 (Middle Weak) wins. `nearest` would pick
    index 1, so the result shows init_ai is used.
    Non-goal: this layout gives index 2 under squared-distance normalisation and
    for a durability-only score too; those two distinctions are covered by
    tests/test_tactical_ai.py (initial close_weak linear distance, weakest).
    """
    database = {
        "Name": ["Shooter", "Close Strong", "Middle Weak", "Far Strong"],
        "Allegiance": ["A", "B", "B", "B"],
        "HP": [10, 100, 1, 100],
        "Armor": [0, 0, 0, 0],
        "Damage": [1, 1, 1, 1],
        "Accuracy": [0, 0, 0, 0],
        "Miss": [0, 0, 0, 0],
        "Movement Speed": [0.1, 0.1, 0.1, 0.1],
        "Range": [1, 1, 1, 1],
    }
    battle = bsm.Battle(database, use_tqdm=False)
    battle.create_army(
        [
            bsm.Composite(
                "Shooter",
                1,
                pos_dist=_FixedSampling(0.0),
                init_ai="close_weak",
            ),
            bsm.Composite("Close Strong", 1, pos_dist=_FixedSampling(2.0)),
            bsm.Composite("Middle Weak", 1, pos_dist=_FixedSampling(2.8)),
            bsm.Composite("Far Strong", 1, pos_dist=_FixedSampling(4.0)),
        ]
    )

    battle._presim()

    assert battle.M_ is not None
    assert battle.M_["target"][0] == 2


def _valid_database() -> dict[str, list[object]]:
    return {
        "Name": ["A"],
        "Allegiance": ["Team A"],
        "HP": [10],
        "Armor": [0],
        "Damage": [1],
        "Accuracy": [50],
        "Miss": [25],
        "Movement Speed": [0.1],
        "Range": [1],
    }


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("HP", 0, "HP"),
        ("Armor", -1, "Armor"),
        ("Damage", -1, "Damage"),
        ("Accuracy", 101, "Accuracy"),
        ("Miss", -1, "Miss"),
        ("Movement Speed", -0.1, "Movement Speed"),
        ("Range", 0, "Range"),
        ("Damage", np.nan, "finite"),
        ("Damage", np.inf, "finite"),
        ("Damage", True, "boolean"),
    ],
)
def test_database_rejects_invalid_numeric_values(column, value, message):
    database = _valid_database()
    database[column] = [value]

    with pytest.raises(ValueError, match=message):
        bsm.Battle(database)


def test_database_rejects_empty_or_duplicate_names():
    empty_name = _valid_database()
    empty_name["Name"] = [""]
    with pytest.raises(ValueError, match="non-empty"):
        bsm.Battle(empty_name)

    duplicate_name = {key: values * 2 for key, values in _valid_database().items()}
    duplicate_name["Name"] = ["Unit", "unit"]
    with pytest.raises(ValueError, match="unique"):
        bsm.Battle(duplicate_name)


def test_miss_column_is_loaded_as_target_dodge():
    database = {key: values * 2 for key, values in _valid_database().items()}
    database["Name"] = ["A", "B"]
    database["Allegiance"] = ["Team A", "Team B"]
    database["Miss"] = [25, 0]
    battle = bsm.Battle(
        database,
        bounds=(-10.0, 10.0, -10.0, 10.0),
    )
    battle.create_army(
        [
            bsm.Composite("A", 1),
            bsm.Composite("B", 1),
        ]
    )

    battle._presim()

    assert battle.M_ is not None
    assert battle.M_["dodge"][0] == 0.25
