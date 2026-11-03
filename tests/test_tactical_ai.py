"""Micro scenarios for rules-v1 target selection, hit_and_run and armor merging.

Claims (docs/current-spec.md "Per-Unit Target Selection", "hit_and_run";
docs/simulation-rules.md): each doctrine picks the enemy its definition names, and
differs from `nearest` in the scenarios below; hit_and_run retreats, approaches and
falls back sideways at the boundary; same-tick hits are summed before armor.
Expected targets/positions are derived by hand in each docstring. Non-goals:
statistical behaviour of doctrines and the unspecified "advantage" test of
hit_and_run (see the report, docs/current-spec.md disagrees with the kernel).
"""

from __future__ import annotations

from typing import Any

import numpy as np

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
    """A (x=5) and B (x=7) are 2 apart; B's range is 10, so A steps away from B by
    its speed 1 -> x = 4. B stays (already in range).
    """
    matrix = build(
        [
            unit(10, 0, 5, range=10, speed=1, ai_func_index=1),
            unit(20, 1, 7, range=10, speed=0, target=0),
        ]
    )
    matrix["target"][0] = 1

    final = run(matrix).final_state

    assert float(final["x"][0]) == 4.0
    assert float(final["x"][1]) == 7.0


def test_hit_and_run_approaches_when_outside_its_own_range() -> None:
    """Distance 8 > A's range 3 and not inside B's range 3: A advances by speed 1."""
    matrix = build(
        [
            unit(10, 0, 1, range=3, speed=1, ai_func_index=1),
            unit(20, 1, 9, range=3, speed=0),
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
    """A is on the x=0 wall, B at x=2 inside B's range, so a direct retreat is
    clipped away. A tries the two lateral cells (0, 4) and (0, 6), both sqrt(5)
    from B; ties go to the larger (x, y) -> (0, 6). From there B is within A's
    range 10, so A fires (docs/current-spec.md, hit_and_run).
    """
    matrix = build(
        [
            unit(10, 0, 0, range=10, speed=1, ai_func_index=1, dmg=1),
            unit(20, 1, 2, range=10, speed=0),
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
