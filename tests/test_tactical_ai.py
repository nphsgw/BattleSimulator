"""Micro scenarios for rules-v1 target selection, hit_and_run and armor merging.

Claims (docs/current-spec.md "Per-Unit Target Selection", "hit_and_run";
docs/simulation-rules.md): each doctrine picks the enemy its definition names, and
differs from `nearest` in the scenarios below; hit_and_run retreats, approaches and
falls back sideways at the boundary only when it has the speed and range advantage
(docs/current-spec.md "hit_and_run"); same-tick hits are summed before armor.
Expected targets/positions are derived by hand in each docstring. Non-goal:
statistical behaviour of doctrines.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

import battlesim as bsm
from battlesim.randomness import RandomStreams
from battlesim.simulation._tactical import simulate_tactical

NEAREST, RANDOM, CLOSE_WEAK, WEAKEST, THREAT, FOCUS, OBJECTIVE = range(7)


def unit(stable_id: int, team: int, x: float, y: float = 5.0, **fields: Any) -> dict:
    defaults: dict[str, Any] = {
        "stable_id": stable_id,
        "team": team,
        "x": x,
        "y": y,
        "hp": 100,
        "armor": 0,
        "dmg": 0,
        "acc": 1,
        "range": 1,
        "attack_interval": 1,
        "radius": 0.1,
        "threat_distance_weight": 0.25,
        "threat_durability_weight": 0.15,
        "threat_damage_weight": 0.5,
        "threat_objective_weight": 0.1,
    }
    return {**defaults, **fields}


def build(units: list[dict]) -> np.ndarray:
    matrix = bsm.Battle._generate_M(len(units))
    for index, spec in enumerate(units):
        for name, value in spec.items():
            matrix[name][index] = value
        # By default the unit points at itself, which forces a target selection.
        if "target" not in spec:
            matrix["target"][index] = index
    return matrix


def run(matrix: np.ndarray, *, seed: int = 1, **rule_args: Any) -> Any:
    rule_args.setdefault("line_of_sight", False)
    rule_args.setdefault("collision", False)
    rule_args.setdefault("max_ticks", 1)
    terrain = bsm.Terrain((0.0, 10.0, 0.0, 10.0), 1.0, None).generate()
    return simulate_tactical(
        matrix,
        terrain,
        rules=bsm.BattleRules(**rule_args),
        streams=RandomStreams.from_seed(seed),
        scenario_id="ai",
        simulator_version=bsm.__version__,
    )


def chosen_target(run_result: Any, actor_id: int) -> int:
    targets = [
        event.target_id
        for event in run_result.result.events
        if event.kind == "target" and event.actor_id == actor_id
    ]
    assert len(targets) == 1
    assert targets[0] is not None
    return int(targets[0])


def test_weakest_picks_lowest_hp_plus_armor() -> None:
    """Durability (hp + armor): id 20 = 50 (nearest), id 30 = 40 + 30 = 70, id 40 = 45
    (farthest). `weakest` must pick 40. nearest would pick 20; an hp-only score
    would pick 30.
    """
    matrix = build(
        [
            unit(10, 0, 5, target_ai_func_index=WEAKEST),
            unit(20, 1, 6, hp=50),
            unit(30, 1, 8, hp=40, armor=30),
            unit(40, 1, 10, hp=45),
        ]
    )

    assert chosen_target(run(matrix), 10) == 40


def test_close_weak_balances_distance_and_durability() -> None:
    """Enemies at distance 1/2/5 with durability 100/10/5. Normalised distance
    0/.25/1 and durability 1/.0526/0 give scores .3/.1908/.7 (0.7 d + 0.3 h), so
    close_weak picks id 30; nearest would pick 20 and weakest 40.
    """
    matrix = build(
        [
            unit(10, 0, 5, target_ai_func_index=CLOSE_WEAK),
            unit(20, 1, 6, hp=100),
            unit(30, 1, 7, hp=10),
            unit(40, 1, 10, hp=5),
        ]
    )

    assert chosen_target(run(matrix), 10) == 30


def test_close_weak_weights_distance_above_durability() -> None:
    """Near durable enemy (id 20, d=1, hp 100) vs far weak enemy (id 30, d=4, hp 10).
    Normalised scores are 0.7*0 + 0.3*1 = 0.3 and 0.7*1 + 0.3*0 = 0.7, so the near
    one wins. Swapping the 0.7/0.3 weights would pick id 30.
    """
    matrix = build(
        [
            unit(10, 0, 5, target_ai_func_index=CLOSE_WEAK),
            unit(20, 1, 6, hp=100),
            unit(30, 1, 9, hp=10),
        ]
    )

    assert chosen_target(run(matrix), 10) == 20


def test_highest_threat_follows_the_doctrine_weights() -> None:
    """A near enemy (x=6, dmg 1) and a far enemy (x=9, dmg 9). Weights (1,0,0,0) pick
    the near one, (0,0,1,0) the high-damage far one. Stable IDs are swapped between
    layouts so a tie-break on stable ID cannot produce the expected answer by
    accident when a weight is ignored.
    """

    def pick(
        weights: tuple[float, float, float, float], near_id: int, far_id: int
    ) -> int:
        matrix = build(
            [
                unit(
                    10,
                    0,
                    5,
                    target_ai_func_index=THREAT,
                    threat_distance_weight=weights[0],
                    threat_durability_weight=weights[1],
                    threat_damage_weight=weights[2],
                    threat_objective_weight=weights[3],
                ),
                unit(near_id, 1, 6, dmg=1),
                unit(far_id, 1, 9, dmg=9),
            ]
        )
        return chosen_target(run(matrix), 10)

    assert pick((1, 0, 0, 0), near_id=20, far_id=30) == 20
    assert pick((1, 0, 0, 0), near_id=30, far_id=20) == 30
    assert pick((0, 0, 1, 0), near_id=20, far_id=30) == 30
    assert pick((0, 0, 1, 0), near_id=30, far_id=20) == 20


def test_focus_fire_prefers_the_enemy_allies_already_target() -> None:
    """Ally 11 already targets far enemy 40 (index 3); enemy 30 is nearer to unit
    10. focus_fire scores -(allies targeting) + tiny distance term, so 10 picks 40.
    """
    matrix = build(
        [
            unit(10, 0, 5, target_ai_func_index=FOCUS),
            unit(11, 0, 5, y=6, target=3),
            unit(30, 1, 6),
            unit(40, 1, 9),
        ]
    )

    assert chosen_target(run(matrix), 10) == 40


def test_objective_priority_picks_the_enemy_closest_to_the_objective() -> None:
    """Objective at (9, 5). Enemy 20 is nearest to the actor but 3 from the
    objective; enemy 30 is farther from the actor but 1 from the objective.
    """
    matrix = build(
        [
            unit(10, 0, 3, target_ai_func_index=OBJECTIVE),
            unit(20, 1, 4, y=8),
            unit(30, 1, 8),
        ]
    )

    result = run(matrix, objectives=(bsm.ObjectiveZone(9, 5, 0.5, 50),))

    assert chosen_target(result, 10) == 30


def test_random_target_is_reproducible_and_uses_every_enemy() -> None:
    """Same seed -> same pick; across fixed seeds 0..19 both enemies are chosen."""

    def pick(seed: int) -> int:
        matrix = build(
            [
                unit(10, 0, 5, target_ai_func_index=RANDOM),
                unit(20, 1, 6),
                unit(30, 1, 4),
            ]
        )
        return chosen_target(run(matrix, seed=seed), 10)

    assert pick(3) == pick(3)
    assert {pick(seed) for seed in range(20)} == {20, 30}


# --- hit_and_run -------------------------------------------------------------


def test_hit_and_run_retreats_when_inside_the_targets_range() -> None:
    """A has the advantage (speed 1 > 0, range 10 > 5). A (x=5) and B (x=7) are 2
    apart, inside B's range 5, so A steps away by its speed 1 -> x = 4. B stays.
    """
    matrix = build(
        [
            unit(10, 0, 5, range=10, speed=1, ai_func_index=1),
            unit(20, 1, 7, range=5, speed=0, target=0),
        ]
    )
    matrix["target"][0] = 1

    final = run(matrix).final_state

    assert float(final["x"][0]) == 4.0
    assert float(final["x"][1]) == 7.0


def test_hit_and_run_approaches_when_outside_its_own_range() -> None:
    """A has the advantage (range 3 > 2, speed 1 > 0). Distance 8 > A's range 3 and
    outside B's range 2: A advances by speed 1.
    """
    matrix = build(
        [
            unit(10, 0, 1, range=3, speed=1, ai_func_index=1),
            unit(20, 1, 9, range=2, speed=0),
        ]
    )
    matrix["target"][0] = 1

    assert float(run(matrix).final_state["x"][0]) == 2.0


def test_approach_stops_at_the_range_edge_instead_of_overshooting() -> None:
    """Distance 8, range 3, speed 7: only 8 - 3 = 5 is needed, so x goes 1 -> 6, not 8."""
    matrix = build(
        [
            unit(10, 0, 1, range=3, speed=7),
            unit(20, 1, 9, range=3, speed=0),
        ]
    )
    matrix["target"][0] = 1

    assert float(run(matrix).final_state["x"][0]) == 6.0


def test_hit_and_run_steps_sideways_at_the_boundary_and_still_shoots() -> None:
    """A has the advantage and is on the x=0 wall; B (range 5) is at x=2, so a direct
    retreat is clipped away. A tries the two lateral cells (0, 4) and (0, 6), both sqrt(5)
    from B; ties go to the larger (x, y) -> (0, 6). From there B is within A's
    range 10, so A fires (docs/current-spec.md, hit_and_run).
    """
    matrix = build(
        [
            unit(10, 0, 0, range=10, speed=1, ai_func_index=1, dmg=1),
            unit(20, 1, 2, range=5, speed=0),
        ]
    )
    matrix["target"][0] = 1

    result = run(matrix)

    assert (float(result.final_state["x"][0]), float(result.final_state["y"][0])) == (
        0.0,
        6.0,
    )
    assert any(
        event.kind == "shot" and event.actor_id == 10 for event in result.result.events
    )


@pytest.mark.parametrize(
    ("label", "actor_speed", "actor_range", "target_speed", "target_range"),
    [
        ("equal speed", 1, 10, 1, 5),
        ("slower", 1, 10, 2, 5),
        ("equal range", 1, 10, 0, 10),
        ("shorter range", 1, 4, 0, 5),
    ],
)
def test_hit_and_run_without_the_advantage_behaves_like_aggressive(
    label: str,
    actor_speed: float,
    actor_range: float,
    target_speed: float,
    target_range: float,
) -> None:
    """Claim (docs/current-spec.md "hit_and_run"): unless speed AND range are both
    strictly greater than the target's, hit_and_run is the aggressive behaviour.
    A at x=5 is 2 from B, inside B's range (so an advantaged unit would retreat), but
    here it must neither retreat nor step sideways: positions equal the aggressive
    run (A stays in range and does not move). Rejects retreating without the
    advantage, and tests both strictness boundaries (== speed, == range).
    """

    def final_x(ai: int) -> tuple[float, float]:
        matrix = build(
            [
                unit(10, 0, 5, range=actor_range, speed=actor_speed, ai_func_index=ai),
                unit(20, 1, 7, range=target_range, speed=target_speed),
            ]
        )
        matrix["target"][0] = 1
        state = run(matrix).final_state
        return float(state["x"][0]), float(state["y"][0])

    assert final_x(1) == final_x(0), label
    assert final_x(1)[0] != 4.0, label


def test_hit_and_run_without_the_advantage_does_not_step_sideways_at_a_wall() -> None:
    """Same wall layout as the sideways test, but A's range equals B's (no
    advantage): A stays at (0, 5) and still fires from where it stands.
    """
    matrix = build(
        [
            unit(10, 0, 0, range=10, speed=1, ai_func_index=1, dmg=1),
            unit(20, 1, 2, range=10, speed=0),
        ]
    )
    matrix["target"][0] = 1

    result = run(matrix)
    state = result.final_state

    assert (float(state["x"][0]), float(state["y"][0])) == (0.0, 5.0)
    assert any(
        event.kind == "shot" and event.actor_id == 10 for event in result.result.events
    )


# --- same-tick damage and armor ----------------------------------------------


def test_same_tick_hits_are_summed_before_armor_absorbs() -> None:
    """Two attackers (dmg 4 each) at distance 0 hit one target (armor 5, hp 100).
    Total 8 -> armor 0, hp 97, and each attacker is credited 4. Rejects applying
    each hit against the tick-start armor (both fully absorbed -> hp 100).
    """
    matrix = build(
        [
            unit(10, 0, 5, dmg=4, range=20, target=2),
            unit(11, 0, 5, dmg=4, range=20, target=2),
            unit(30, 1, 5, armor=5, range=20, target=0),
        ]
    )

    result = run(matrix).result

    defender = next(team for team in result.teams if team.team_id == 1)
    assert defender.remaining_armor == 0
    assert defender.remaining_hp == 97
    dealt = {
        event.actor_id: event.value
        for event in result.events
        if event.kind == "damage" and event.target_id == 30
    }
    assert dealt == {10: 4.0, 11: 4.0}


# --- initial target selection must use the same scores as in-battle selection -----


def _initial_target_database(hps: dict[str, float]) -> dict[str, Any]:
    names = ["Actor", *hps]
    return {
        "Name": names,
        "Allegiance": ["A", *["B"] * len(hps)],
        "HP": [100.0, *hps.values()],
        "Armor": [0] * len(names),
        "Damage": [0] * len(names),
        "Accuracy": [100] * len(names),
        "Miss": [0] * len(names),
        "Movement Speed": [0] * len(names),
        "Range": [1] * len(names),
        "Attack Interval": [1] * len(names),
        "Radius": [0.1] * len(names),
    }


def _initial_target_index(
    hps: dict[str, float],
    xs: dict[str, float],
    *,
    init_ai: str,
    weights: tuple[float, float, float, float] = (0.25, 0.15, 0.5, 0.1),
    objectives: tuple[bsm.ObjectiveZone, ...] = (),
) -> int:
    battle = bsm.Battle(
        _initial_target_database(hps),
        bounds=(-5.0, 5.0, -5.0, 5.0),
        use_tqdm=False,
        rules=bsm.BattleRules(max_ticks=1, objectives=objectives),
    )
    battle.create_army(
        [
            bsm.Composite(
                "Actor",
                1,
                init_ai=init_ai,
                doctrine_weights=weights,
                initial_positions=((0.0, 0.0),),
            ),
            *[
                bsm.Composite(name, 1, initial_positions=((xs[name], 0.0),))
                for name in hps
            ],
        ]
    )
    frames = battle.simulate()
    return int(frames[0]["target"][0])


def test_initial_close_weak_normalises_linear_distance_like_in_battle_selection() -> (
    None
):
    """Claim: close_weak uses distance normalised linearly to 0..1
    (docs/simulation-rules.md), at the start of the battle as well as on
    reselection. Enemies at x = 1, 2, 4 with durability 100, 70, 50:
    linear distance 0, 1/3, 1; durability 1, 0.4, 0 -> scores 0.3, 0.3533, 0.7 so
    the first enemy (index 1) is chosen. Normalising squared distance (0, .2, 1)
    would give 0.3, 0.26, 0.7 and choose index 2.
    """
    hps = {"E1": 100.0, "E2": 70.0, "E3": 50.0}
    xs = {"E1": 1.0, "E2": 2.0, "E3": 4.0}

    assert _initial_target_index(hps, xs, init_ai="close_weak") == 1


def test_initial_highest_threat_uses_the_objective_weight() -> None:
    """Claim: highest_threat includes objective importance with its doctrine weight
    (docs/current-spec.md, highest_threat). With weights (0,0,0,1) the enemy nearer
    the objective at x=4.5 wins. The two layouts swap which enemy stands there, so
    a stable-ID tie-break cannot give the right answer by accident.
    """
    objective = (bsm.ObjectiveZone(4.5, 0.0, 0.5, 50),)
    hps = {"E1": 100.0, "E2": 100.0}

    near_e2 = _initial_target_index(
        hps,
        {"E1": 1.0, "E2": 4.0},
        init_ai="highest_threat",
        weights=(0, 0, 0, 1),
        objectives=objective,
    )
    near_e1 = _initial_target_index(
        hps,
        {"E1": 4.0, "E2": 1.0},
        init_ai="highest_threat",
        weights=(0, 0, 0, 1),
        objectives=objective,
    )

    assert near_e2 == 2
    assert near_e1 == 1


def test_initial_selection_treats_only_near_exact_scores_as_ties() -> None:
    """Claim (docs/simulation-rules.md): a tie means relative 1e-7 / absolute 1e-9,
    the same for initial selection and reselection. Enemies at x = 4.0 and
    4.0000024 (5 float32 steps; squared-distance gap ~1.2e-6 relative) are NOT tied,
    so the nearer one wins in both layouts. A looser tolerance (numpy defaults,
    rtol 1e-5) would treat them as tied and let the stable ID decide, which is wrong
    in one of the two layouts.
    """
    hps = {"E1": 100.0, "E2": 100.0}

    def pick(x1: float, x2: float) -> int:
        return _initial_target_index(
            hps, {"E1": x1, "E2": x2}, init_ai="nearest", weights=(1, 0, 0, 0)
        )

    assert pick(4.0, 4.0000024) == 1
    assert pick(4.0000024, 4.0) == 2


# --- metamorphic checks on the rules-1.1 paths (hit_and_run, doctrines) --------


def _doctrine_battle(
    seed: int,
    *,
    reverse_registration: bool,
    swap_labels: bool,
) -> bsm.Battle:
    database = {
        "Name": ["Red", "Blue"],
        "Allegiance": ["B", "A"] if swap_labels else ["A", "B"],
        "HP": [40, 40],
        "Armor": [5, 0],
        "Damage": [8, 6],
        "Accuracy": [70, 70],
        "Miss": [10, 10],
        "Movement Speed": [2, 1],
        "Range": [4, 3],
        "Attack Interval": [1, 1],
        "Radius": [0.3, 0.3],
    }
    battle = bsm.Battle(
        database,
        bounds=(-10.0, 10.0, -10.0, 10.0),
        use_tqdm=False,
        seed=seed,
        rules=bsm.BattleRules(max_ticks=30),
    )
    groups = [
        bsm.Composite(
            "Red",
            3,
            pos_dist=bsm.Sampling("uniform", -8, -2),
            init_ai="close_weak",
            rolling_ai="highest_threat",
            decision_ai="hit_and_run",
        ),
        bsm.Composite(
            "Blue",
            3,
            pos_dist=bsm.Sampling("uniform", 2, 8),
            init_ai="highest_threat",
            rolling_ai="close_weak",
            doctrine_weights=(0.4, 0.2, 0.3, 0.1),
        ),
    ]
    battle.create_army(groups[::-1] if reverse_registration else groups)
    battle.simulate()
    return battle


def test_registration_order_does_not_change_results_for_new_doctrine_paths() -> None:
    """Claim: registration order is not a tactical input, also on the paths that
    rules 1.1 changed (hit_and_run advantage, close_weak / highest_threat initial
    and rolling selection). Compared over fixed seeds 0..7: identical scenario ID,
    termination, winners, team results and event log.
    """
    for seed in range(8):
        first = _doctrine_battle(seed, reverse_registration=False, swap_labels=False)
        second = _doctrine_battle(seed, reverse_registration=True, swap_labels=False)
        assert first.result_ is not None and second.result_ is not None

        assert first.result_.scenario_id == second.result_.scenario_id, seed
        assert first.result_.ticks == second.result_.ticks, seed
        assert first.result_.termination_reason == second.result_.termination_reason, (
            seed
        )
        assert first.result_.winner_team_ids == second.result_.winner_team_ids, seed
        assert first.result_.teams == second.result_.teams, seed
        assert first.result_.events == second.result_.events, seed


def test_team_label_exchange_does_not_change_outcome_for_new_doctrine_paths() -> None:
    """Claim: swapping the team labels (not the unit stats) does not change ticks,
    termination, winners, the event log or the team results (apart from the labels,
    which must differ), on the same rules-1.1 paths, for seeds 0..7.
    """
    for seed in range(8):
        plain = _doctrine_battle(seed, reverse_registration=False, swap_labels=False)
        swapped = _doctrine_battle(seed, reverse_registration=False, swap_labels=True)
        assert plain.result_ is not None and swapped.result_ is not None

        assert plain.result_.ticks == swapped.result_.ticks, seed
        assert plain.result_.termination_reason == swapped.result_.termination_reason
        assert plain.result_.winner_team_ids == swapped.result_.winner_team_ids, seed
        assert plain.result_.events == swapped.result_.events, seed
        assert [
            dataclasses.replace(team, team_label=None) for team in plain.result_.teams
        ] == [
            dataclasses.replace(team, team_label=None) for team in swapped.result_.teams
        ], seed
        assert [team.team_label for team in plain.result_.teams] != [
            team.team_label for team in swapped.result_.teams
        ], seed


# --- same-name groups that differ only in doctrine ------------------------------


def _same_name_groups_battle(seed: int, *, swap: bool) -> bsm.Battle:
    database = {
        "Name": ["Red", "Blue"],
        "Allegiance": ["A", "B"],
        "HP": [30, 30],
        "Armor": [0, 0],
        "Damage": [8, 6],
        "Accuracy": [70, 70],
        "Miss": [10, 10],
        "Movement Speed": [2, 1],
        "Range": [4, 3],
        "Attack Interval": [1, 1],
        "Radius": [0.3, 0.3],
    }
    battle = bsm.Battle(
        database,
        bounds=(-10.0, 10.0, -10.0, 10.0),
        use_tqdm=False,
        seed=seed,
        rules=bsm.BattleRules(max_ticks=30),
    )
    same_place = bsm.Sampling("uniform", -8, -2)
    aggressive = bsm.Composite(
        "Red", 2, pos_dist=same_place, init_ai="nearest", decision_ai="aggressive"
    )
    skirmisher = bsm.Composite(
        "Red",
        2,
        pos_dist=same_place,
        init_ai="close_weak",
        rolling_ai="weakest",
        decision_ai="hit_and_run",
    )
    blue = bsm.Composite("Blue", 3, pos_dist=bsm.Sampling("uniform", 2, 8))
    battle.create_army(
        [skirmisher, aggressive, blue] if swap else [aggressive, skirmisher, blue]
    )
    battle.simulate()
    return battle


def test_groups_differing_only_in_doctrine_are_order_independent() -> None:
    """Claim: registration order is not an input even when two groups share team,
    unit name and placement and differ only in AI / doctrine (docs/simulation-rules.md
    Version History 1.1; docs/product-rules.md priority 1). Scenario ID, trial ID and
    the whole result (including the event log) must be identical when the two
    groups are registered in the opposite order, for seeds 0..5. Before the fix the
    sort key ignored the AI fields and unit identities followed registration order.
    """
    for seed in range(6):
        first = _same_name_groups_battle(seed, swap=False).result_
        second = _same_name_groups_battle(seed, swap=True).result_
        assert first is not None and second is not None

        assert first.scenario_id == second.scenario_id, seed
        assert first.trial_id == second.trial_id, seed
        assert first == second, seed


# --- crowded layouts: several simultaneous overlaps per unit --------------------


def _crowded_battle(seed: int, order: tuple[int, ...]) -> bsm.Battle:
    """Four groups (two share team A) packed so units overlap several others."""
    database = {
        "Name": ["Red", "Green", "Blue", "Gold"],
        "Allegiance": ["A", "A", "B", "B"],
        "HP": [60, 50, 70, 40],
        "Armor": [0, 5, 0, 0],
        "Damage": [3, 4, 3, 5],
        "Accuracy": [60, 60, 60, 60],
        "Miss": [10, 10, 10, 10],
        "Movement Speed": [1.0, 1.5, 1.0, 2.0],
        "Range": [1.5, 1.5, 1.5, 2.0],
        "Attack Interval": [1, 1, 1, 1],
        "Radius": [0.3, 0.45, 0.35, 0.25],
    }
    battle = bsm.Battle(
        database,
        bounds=(-10.0, 10.0, -10.0, 10.0),
        use_tqdm=False,
        seed=seed,
        rules=bsm.BattleRules(max_ticks=25),
    )
    groups = [
        bsm.Composite("Red", 5, pos_dist=bsm.Sampling("uniform", -3, -1)),
        bsm.Composite(
            "Green",
            5,
            pos_dist=bsm.Sampling("uniform", -3, -1),
            decision_ai="hit_and_run",
            doctrine_weights=(0.5, 0.1, 0.3, 0.1),
        ),
        bsm.Composite("Blue", 6, pos_dist=bsm.Sampling("uniform", 1, 3)),
        bsm.Composite(
            "Gold", 4, pos_dist=bsm.Sampling("uniform", 1, 3), rolling_ai="weakest"
        ),
    ]
    battle.create_army([groups[index] for index in order])
    battle.simulate()
    return battle


def test_crowded_layouts_are_independent_of_registration_order() -> None:
    """Claim (docs/model-contract.md, docs/product-rules.md priority 1): with several
    simultaneous overlaps per unit, the whole result - events, team results and the
    exported scenario features - is identical for every registration order. Four
    groups with different radii and doctrine weights, orders (0,1,2,3), (3,2,1,0),
    (1,3,0,2), seeds 0..5. Rejects float sums taken in array order, in collision
    corrections and in the scenario feature means alike.
    """
    for seed in range(6):
        reference = _crowded_battle(seed, (0, 1, 2, 3)).result_
        assert reference is not None
        for order in ((3, 2, 1, 0), (1, 3, 0, 2)):
            other = _crowded_battle(seed, order).result_
            assert other is not None

            assert other.scenario_id == reference.scenario_id, (seed, order)
            assert other.events == reference.events, (seed, order)
            assert other.teams == reference.teams, (seed, order)
            assert other.scenario_features == reference.scenario_features, (
                seed,
                order,
            )


# --- tie tolerance: both selection paths, both sides of the boundary -------------

# Squared distances from an actor at (5, 5), as float32 scores (found by searching
# adjacent float32 values): NEAR_A scores 3.999998092651367, NEAR_B scores
# 3.9999983310699463, one float32 step (6e-8 relative) higher. NEAR_A is strictly
# nearer, but within the documented tie tolerance (relative 1e-7).
NEAR_A = (6.999999523162842, 5.0)
NEAR_B = (3.000000476837158, 4.999402046203613)


def _reselected_target(first: tuple[float, float], second: tuple[float, float]) -> int:
    """Run one tick; return the stable ID unit 10 picks among enemies 20 and 30
    placed at `first` / `second` (enemy 20 is the lower stable ID)."""
    matrix = build(
        [
            unit(10, 0, 5, target_ai_func_index=NEAREST),
            unit(20, 1, first[0], y=first[1]),
            unit(30, 1, second[0], y=second[1]),
        ]
    )
    return chosen_target(run(matrix), 10)


def test_reselection_treats_float_adjacent_scores_as_a_tie_decided_by_stable_id() -> (
    None
):
    """Claim (docs/simulation-rules.md): scores within relative 1e-7 are tied and
    the lower stable ID wins. NEAR_A is strictly nearer than NEAR_B but tied with
    it, so unit 20 is chosen whichever of the two positions it stands on (this
    includes the layout where 20 is the farther one). Rejects strict equality.
    """
    assert _reselected_target(NEAR_B, NEAR_A) == 20
    assert _reselected_target(NEAR_A, NEAR_B) == 20


def test_reselection_prefers_the_strictly_nearer_enemy_when_not_tied() -> None:
    """Counterpart: 4.0 vs 4.0000024 from x=1 give squared distances ~1.2e-6 apart
    (relative), well above 1e-7, so the nearer one wins in both layouts. Rejects a
    loose tolerance such as the numpy default rtol 1e-5.
    """
    near, far = (5.0, 5.0), (5.0000024, 5.0)

    def pick(first: tuple[float, float], second: tuple[float, float]) -> int:
        matrix = build(
            [
                unit(10, 0, 1, target_ai_func_index=NEAREST),
                unit(20, 1, first[0], y=first[1]),
                unit(30, 1, second[0], y=second[1]),
            ]
        )
        return chosen_target(run(matrix), 10)

    assert pick(near, far) == 20
    assert pick(far, near) == 30


def test_initial_selection_treats_float_adjacent_scores_as_a_tie() -> None:
    """Same tie as above, through the initial selection in Battle._presim. The
    lower stable ID must win in both assignments; the test asserts that the lower ID
    was the farther enemy in one of them and the nearer in the other, so the result
    cannot come from distance alone.
    """
    hps = {"E1": 100.0, "E2": 100.0}
    lower_is_nearer = set()
    for first, second in ((NEAR_A, NEAR_B), (NEAR_B, NEAR_A)):
        battle = bsm.Battle(
            _initial_target_database(hps),
            bounds=(0.0, 10.0, 0.0, 10.0),
            use_tqdm=False,
            rules=bsm.BattleRules(max_ticks=1),
        )
        battle.create_army(
            [
                bsm.Composite(
                    "Actor",
                    1,
                    init_ai="nearest",
                    initial_positions=((5.0, 5.0),),
                ),
                bsm.Composite("E1", 1, initial_positions=(first,)),
                bsm.Composite("E2", 1, initial_positions=(second,)),
            ]
        )
        frames = battle.simulate()
        matrix = battle.M_
        assert matrix is not None
        lower = 1 if matrix["stable_id"][1] < matrix["stable_id"][2] else 2

        assert int(frames[0]["target"][0]) == lower
        lower_is_nearer.add((first if lower == 1 else second) == NEAR_A)
    assert lower_is_nearer == {True, False}
