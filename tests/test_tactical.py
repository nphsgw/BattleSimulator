"""Contract, reproducibility, symmetry, and tactical-kernel tests."""

import json
from pathlib import Path

import numpy as np

import battlesim as bsm
from battlesim.contracts import RESULT_SCHEMA_VERSION, RULES_VERSION
from battlesim.randomness import RandomStreams
from battlesim.simulation._tactical import simulate_tactical


def _database(
    *,
    hp: float = 10,
    damage: float = 2,
    attack_interval: float = 1,
) -> dict[str, list[object]]:
    return {
        "Name": ["A unit", "B unit"],
        "Allegiance": ["A", "B"],
        "HP": [hp, hp],
        "Armor": [0, 0],
        "Damage": [damage, damage],
        "Accuracy": [100, 100],
        "Miss": [0, 0],
        "Movement Speed": [0, 0],
        "Range": [10, 10],
        "Attack Interval": [attack_interval, attack_interval],
        "Radius": [0.1, 0.1],
    }


def _battle(*, seed: int = 3, rules: bsm.BattleRules | None = None) -> bsm.Battle:
    battle = bsm.Battle(
        _database(),
        bounds=(-10.0, 10.0, -10.0, 10.0),
        use_tqdm=False,
        seed=seed,
        rules=rules,
    )
    battle.create_army(
        [
            bsm.Composite("A unit", 1, pos_dist=bsm.Sampling("normal", -1, 0)),
            bsm.Composite("B unit", 1, pos_dist=bsm.Sampling("normal", 1, 0)),
        ]
    )
    return battle


def test_same_seed_produces_identical_result_and_frames():
    battle = _battle(seed=99)

    first_frames = battle.simulate().copy()
    first_result = battle.result_
    second_frames = battle.simulate().copy()

    assert np.array_equal(first_frames, second_frames)
    assert first_result == battle.result_


def test_named_random_streams_are_isolated_between_subsystems():
    """Model contract: draws in one named stream must not perturb another."""
    baseline = RandomStreams.from_seed(123)
    expected_hit_draws = baseline.generator("hit").random(4)

    perturbed = RandomStreams.from_seed(123)
    perturbed.generator("placement").random(100)
    actual_hit_draws = perturbed.generator("hit").random(4)

    assert np.array_equal(actual_hit_draws, expected_hit_draws)


def test_result_records_version_seed_and_termination_contract():
    """Model contract requires traceable versions, seed, IDs, and termination."""
    rules = bsm.BattleRules(
        max_ticks=1,
        stalemate_ticks=2,
        line_of_sight=False,
        collision=False,
    )
    battle = bsm.Battle(
        _database(hp=10, damage=0),
        bounds=(-2.0, 2.0, -2.0, 2.0),
        use_tqdm=False,
        seed=41,
        rules=rules,
    )
    battle.create_army(
        [
            bsm.Composite("A unit", 1, pos_dist=bsm.Sampling("normal", 0, 0)),
            bsm.Composite("B unit", 1, pos_dist=bsm.Sampling("normal", 0, 0)),
        ]
    )

    battle.simulate()

    assert battle.result_ is not None
    assert battle.result_.seed == 41
    assert battle.result_.simulator_version == bsm.__version__
    assert battle.result_.rules_version == RULES_VERSION
    assert battle.result_.schema_version == RESULT_SCHEMA_VERSION
    assert len(battle.result_.scenario_id) == 64
    assert len(battle.result_.trial_id) == 64
    assert battle.result_.termination_reason == bsm.TerminationReason.TIMEOUT


def test_composite_registration_order_does_not_change_aggregate_result():
    first = _battle(seed=7)
    second = bsm.Battle(
        _database(),
        bounds=(-10.0, 10.0, -10.0, 10.0),
        use_tqdm=False,
        seed=7,
    )
    second.create_army(list(reversed(first.composition_)))

    first.simulate()
    second.simulate()

    assert first.result_ is not None
    assert second.result_ is not None
    assert first.result_.scenario_id == second.result_.scenario_id
    assert first.result_.termination_reason == second.result_.termination_reason
    assert first.result_.winner_team_ids == second.result_.winner_team_ids
    assert first.result_.teams == second.result_.teams


def test_simultaneous_damage_allows_mutual_destruction():
    rules = bsm.BattleRules(max_ticks=2, line_of_sight=False, collision=False)
    battle = bsm.Battle(
        _database(hp=1, damage=1),
        bounds=(-2.0, 2.0, -2.0, 2.0),
        use_tqdm=False,
        rules=rules,
    )
    battle.create_army(
        [
            bsm.Composite("A unit", 1, pos_dist=bsm.Sampling("normal", 0, 0)),
            bsm.Composite("B unit", 1, pos_dist=bsm.Sampling("normal", 0, 0)),
        ]
    )

    battle.simulate()

    assert battle.result_ is not None
    assert battle.result_.termination_reason == bsm.TerminationReason.MUTUAL_DESTRUCTION
    assert battle.result_.winner_team_ids == ()


def test_attack_interval_controls_shot_ticks():
    rules = bsm.BattleRules(max_ticks=4, line_of_sight=False, collision=False)
    battle = bsm.Battle(
        _database(hp=100, damage=0, attack_interval=2),
        bounds=(-2.0, 2.0, -2.0, 2.0),
        use_tqdm=False,
        rules=rules,
    )
    battle.create_army(
        [
            bsm.Composite("A unit", 1, pos_dist=bsm.Sampling("normal", -1, 0)),
            bsm.Composite("B unit", 1, pos_dist=bsm.Sampling("normal", 1, 0)),
        ]
    )

    battle.simulate()

    assert battle.result_ is not None
    shot_ticks = [event.tick for event in battle.result_.events if event.kind == "shot"]
    assert shot_ticks == [1, 1, 3, 3]


def test_collision_separates_overlapping_living_units():
    matrix = bsm.Battle._generate_M(2)
    matrix["stable_id"] = [10, 20]
    matrix["team"] = [0, 1]
    matrix["target"] = [1, 0]
    matrix["hp"] = 10
    matrix["range"] = 0.1
    matrix["radius"] = 0.5
    matrix["attack_interval"] = 1
    terrain = bsm.Terrain((-2.0, 2.0, -2.0, 2.0), 1.0, None).generate()

    run = simulate_tactical(
        matrix,
        terrain,
        rules=bsm.BattleRules(
            max_ticks=1,
            line_of_sight=False,
            collision=True,
        ),
        streams=RandomStreams.from_seed(1),
        scenario_id="collision",
        simulator_version=bsm.__version__,
    )

    positions = np.column_stack((run.final_state["x"], run.final_state["y"]))
    assert np.linalg.norm(positions[0] - positions[1]) >= 0.99


def test_collision_prevents_high_speed_enemy_pass_through():
    matrix = bsm.Battle._generate_M(2)
    matrix["stable_id"] = [10, 20]
    matrix["team"] = [0, 1]
    matrix["target"] = [1, 0]
    matrix["hp"] = 10
    matrix["x"] = [-4, 4]
    matrix["speed"] = 10
    matrix["range"] = 0.1
    matrix["radius"] = 0.5
    matrix["attack_interval"] = 1
    terrain = bsm.Terrain((-5.0, 5.0, -5.0, 5.0), 1.0, None).generate()

    run = simulate_tactical(
        matrix,
        terrain,
        rules=bsm.BattleRules(
            max_ticks=1,
            line_of_sight=False,
            collision=True,
        ),
        streams=RandomStreams.from_seed(1),
        scenario_id="crossing",
        simulator_version=bsm.__version__,
    )

    assert run.final_state["x"][0] < run.final_state["x"][1]
    assert run.final_state["x"][1] - run.final_state["x"][0] >= 0.99
    assert run.frames.dtype.names is not None
    assert "density" in run.frames.dtype.names


def test_objective_can_end_battle_without_elimination():
    rules = bsm.BattleRules(
        max_ticks=10,
        line_of_sight=False,
        collision=False,
        objectives=(bsm.ObjectiveZone(0, 0, 0.5, 2),),
    )
    battle = bsm.Battle(
        _database(hp=10, damage=0),
        bounds=(-5.0, 5.0, -5.0, 5.0),
        use_tqdm=False,
        rules=rules,
    )
    battle.create_army(
        [
            bsm.Composite("A unit", 1, pos_dist=bsm.Sampling("normal", 0, 0)),
            bsm.Composite("B unit", 1, pos_dist=bsm.Sampling("normal", 4, 0)),
        ]
    )

    battle.simulate()

    assert battle.result_ is not None
    assert battle.result_.termination_reason == bsm.TerminationReason.OBJECTIVE
    assert battle.result_.winner_team_ids == (0,)


def _spatial_matrix() -> np.ndarray:
    matrix = bsm.Battle._generate_M(2)
    matrix["stable_id"] = [10, 20]
    matrix["team"] = [0, 1]
    matrix["target"] = [1, 0]
    matrix["hp"] = 100
    matrix["dmg"] = 1
    matrix["acc"] = 1
    matrix["range"] = 20
    matrix["attack_interval"] = 1
    matrix["radius"] = 0.1
    matrix["x"] = [1, 9]
    matrix["y"] = [5, 5]
    return matrix


def test_intermediate_terrain_blocks_line_of_sight():
    matrix = _spatial_matrix()
    terrain = bsm.Terrain((0.0, 10.0, 0.0, 10.0), 1.0, "grid")
    terrain._Z = np.zeros((10, 10))
    terrain._Z[4:6, :] = 1

    run = simulate_tactical(
        matrix,
        terrain,
        rules=bsm.BattleRules(
            max_ticks=1,
            line_of_sight=True,
            collision=False,
        ),
        streams=RandomStreams.from_seed(1),
        scenario_id="los",
        simulator_version=bsm.__version__,
    )

    assert not [event for event in run.result.events if event.kind == "shot"]


def test_uphill_movement_records_applied_slope_factor():
    matrix = _spatial_matrix()
    matrix["range"] = 0.1
    matrix["speed"] = [2, 0]
    terrain = bsm.Terrain((0.0, 10.0, 0.0, 10.0), 1.0, "grid")
    terrain._Z = np.repeat(np.linspace(0, 1, 10)[:, None], 10, axis=1)

    run = simulate_tactical(
        matrix,
        terrain,
        rules=bsm.BattleRules(
            max_ticks=1,
            line_of_sight=False,
            collision=False,
        ),
        streams=RandomStreams.from_seed(1),
        scenario_id="slope",
        simulator_version=bsm.__version__,
    )

    assert 0 < run.frames["move_factor"][-1, 0] < 1
    assert run.final_state["x"][0] - matrix["x"][0] < matrix["speed"][0]


def test_cover_reduces_recorded_hit_probability():
    matrix = _spatial_matrix()
    terrain = bsm.Terrain((0.0, 10.0, 0.0, 10.0), 1.0, None).generate()
    cover = bsm.CoverZone(9, 5, 1, hit_multiplier=0.5)

    run = simulate_tactical(
        matrix,
        terrain,
        rules=bsm.BattleRules(
            max_ticks=1,
            line_of_sight=False,
            collision=False,
            covers=(cover,),
        ),
        streams=RandomStreams.from_seed(1),
        scenario_id="cover",
        simulator_version=bsm.__version__,
    )

    shot = next(
        event
        for event in run.result.events
        if event.kind == "shot" and event.actor_id == 10
    )
    assert shot.value is not None
    assert np.isclose(shot.value, 0.4)


def test_translation_and_scale_preserve_flat_micro_scenario_outcome():
    """Claim: translating the world, or scaling position/bounds/range/speed/radius
    together, preserves per-shot hit probability and the hit/damage sequence.

    Basis: docs/validation-plan.md (metamorphic checks) and docs/model-contract.md
    (Validity Boundary). Expected chance is hand-derived: acc 1, dodge 0, distance
    8 (16 when scaled) over range 20 (40), so 1 * (1 - 0.5 * 8 / 20) = 0.8 in all
    three worlds. A distance factor using absolute distance, an unscaled range or a
    position-dependent term changes the scaled/translated chance and fails here.
    Non-goal: terrain, cover and collision are not exercised.
    """
    base = _spatial_matrix()
    base["hp"] = 3
    translated = base.copy()
    translated["x"] += 100
    translated["y"] -= 50
    scaled = base.copy()
    for field in ("x", "y", "range", "speed", "radius"):
        scaled[field] *= 2

    def run(matrix, bounds, scenario_id):
        terrain = bsm.Terrain(bounds, 1.0, None).generate()
        return simulate_tactical(
            matrix,
            terrain,
            rules=bsm.BattleRules(
                max_ticks=3,
                line_of_sight=False,
                collision=False,
            ),
            streams=RandomStreams.from_seed(8),
            scenario_id=scenario_id,
            simulator_version=bsm.__version__,
        ).result

    def combat_log(result):
        return [
            (event.tick, event.kind, event.actor_id, event.target_id, event.value)
            for event in result.events
            if event.kind in {"shot", "hit", "damage"}
        ]

    reference = run(base, (0.0, 10.0, 0.0, 10.0), "base")
    shifted = run(translated, (100.0, 110.0, -50.0, -40.0), "translated")
    doubled = run(scaled, (0.0, 20.0, 0.0, 20.0), "scaled")

    for result in (reference, shifted, doubled):
        shots = [event for event in result.events if event.kind == "shot"]
        assert shots
        assert all(
            event.value is not None and np.isclose(event.value, 0.8) for event in shots
        )
        assert any(event.kind == "hit" for event in result.events)

    assert combat_log(reference) == combat_log(shifted)
    assert combat_log(reference) == combat_log(doubled)
    for other in (shifted, doubled):
        assert reference.termination_reason == other.termination_reason
        assert reference.winner_team_ids == other.winner_team_ids
        assert reference.ticks == other.ticks


def test_different_seeds_produce_non_degenerate_outcomes():
    database = _database(hp=1, damage=1)
    database["Accuracy"] = [50, 50]
    outcomes = set()
    for seed in range(16):
        battle = bsm.Battle(
            database,
            bounds=(-2.0, 2.0, -2.0, 2.0),
            use_tqdm=False,
            seed=seed,
            rules=bsm.BattleRules(
                max_ticks=1,
                stalemate_ticks=2,
                line_of_sight=False,
                collision=False,
            ),
        )
        battle.create_army(
            [
                bsm.Composite("A unit", 1, pos_dist=bsm.Sampling("normal", 0, 0)),
                bsm.Composite("B unit", 1, pos_dist=bsm.Sampling("normal", 0, 0)),
            ]
        )
        battle.simulate()
        assert battle.result_ is not None
        outcomes.add(
            (battle.result_.termination_reason, battle.result_.winner_team_ids)
        )

    assert len(outcomes) > 1


def test_damage_is_monotonic_in_an_isolated_duel():
    def duration(damage: float) -> int:
        database = _database(hp=10, damage=0)
        database["Damage"] = [damage, 0]
        battle = bsm.Battle(
            database,
            bounds=(-2.0, 2.0, -2.0, 2.0),
            use_tqdm=False,
            rules=bsm.BattleRules(
                max_ticks=20,
                line_of_sight=False,
                collision=False,
            ),
        )
        battle.create_army(
            [
                bsm.Composite("A unit", 1, pos_dist=bsm.Sampling("normal", 0, 0)),
                bsm.Composite("B unit", 1, pos_dist=bsm.Sampling("normal", 0, 0)),
            ]
        )
        battle.simulate()
        assert battle.result_ is not None
        return battle.result_.ticks

    # Hand-derived: hp 10, hit chance 1 at distance 0, so ceil(10 / damage) ticks.
    assert duration(5) == 2
    assert duration(1) == 10


def test_timeout_and_stalemate_are_distinct():
    def terminate(rules: bsm.BattleRules) -> bsm.TerminationReason:
        battle = bsm.Battle(
            _database(hp=10, damage=0),
            bounds=(-2.0, 2.0, -2.0, 2.0),
            use_tqdm=False,
            rules=rules,
        )
        battle.create_army(
            [
                bsm.Composite("A unit", 1, pos_dist=bsm.Sampling("normal", 0, 0)),
                bsm.Composite("B unit", 1, pos_dist=bsm.Sampling("normal", 0, 0)),
            ]
        )
        battle.simulate()
        assert battle.result_ is not None
        return battle.result_.termination_reason

    assert (
        terminate(
            bsm.BattleRules(
                max_ticks=10,
                stalemate_ticks=2,
                line_of_sight=False,
                collision=False,
            )
        )
        == bsm.TerminationReason.STALEMATE
    )
    assert (
        terminate(
            bsm.BattleRules(
                max_ticks=2,
                stalemate_ticks=10,
                line_of_sight=False,
                collision=False,
            )
        )
        == bsm.TerminationReason.TIMEOUT
    )


def test_multi_team_result_and_state_bounds():
    database = {
        "Name": ["A", "B", "C"],
        "Allegiance": ["A", "B", "C"],
        "HP": [1, 1, 1],
        "Armor": [0, 0, 0],
        "Damage": [2, 2, 2],
        "Accuracy": [100, 100, 100],
        "Miss": [0, 0, 0],
        "Movement Speed": [0, 0, 0],
        "Range": [10, 10, 10],
    }
    battle = bsm.Battle(
        database,
        bounds=(-2.0, 2.0, -2.0, 2.0),
        use_tqdm=False,
        rules=bsm.BattleRules(
            max_ticks=2,
            line_of_sight=False,
            collision=False,
        ),
    )
    battle.create_army(
        [
            bsm.Composite(name, 1, pos_dist=bsm.Sampling("normal", 0, 0))
            for name in ("A", "B", "C")
        ]
    )

    battle.simulate()

    assert battle.result_ is not None
    assert len(battle.result_.teams) == 3
    assert all(team.remaining_hp >= 0 for team in battle.result_.teams)
    assert all(team.remaining_armor >= 0 for team in battle.result_.teams)


def test_team_label_exchange_exchanges_reported_winner_label():
    first = _battle(seed=4)
    swapped_database = _database()
    swapped_database["Allegiance"] = ["B", "A"]
    second = bsm.Battle(
        swapped_database,
        bounds=(-10.0, 10.0, -10.0, 10.0),
        use_tqdm=False,
        seed=4,
    )
    second.create_army(first.composition_)

    first.simulate()
    second.simulate()

    assert first.result_ is not None
    assert second.result_ is not None
    assert first.result_.winner_team_ids == second.result_.winner_team_ids
    if first.result_.winner_team_ids:
        winner = first.result_.winner_team_ids[0]
        first_team = next(
            team for team in first.result_.teams if team.team_id == winner
        )
        second_team = next(
            team for team in second.result_.teams if team.team_id == winner
        )
        assert first_team.team_label != second_team.team_label


def test_tactical_v1_baseline_distribution():
    baseline_path = Path(__file__).parent / "baselines" / "tactical-v1.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    # Baseline = change detector (docs/validation-plan.md), 32 fixed seeds, exact
    # win/undecided counts and mean_ticks within np.isclose defaults. Placement
    # scale is 0, so only the hit stream varies: this does not exercise B1's
    # shots and is not evidence of tactical validity. If RULES_VERSION changes,
    # regenerate the baseline and update its rules_version.
    assert baseline["rules_version"] == RULES_VERSION
    scenario = bsm.BattleScenario(
        armies=(
            bsm.ArmySpec("B1 battledroid", 1, position_parameters=(-1.0, 0.0)),
            bsm.ArmySpec("Clone Trooper", 1, position_parameters=(1.0, 0.0)),
        ),
        bounds=(-3.0, 3.0, -3.0, 3.0),
        family="baseline-duel",
        rules=bsm.BattleRules(
            max_ticks=20,
            line_of_sight=False,
            collision=False,
        ),
    )
    results = []
    for seed in range(baseline["seeds"]):
        battle = scenario.run(seed=seed)
        assert battle.result_ is not None
        results.append(battle.result_)

    assert (
        sum(0 in result.winner_team_ids for result in results)
        == baseline["team_0_wins"]
    )
    assert (
        sum(1 in result.winner_team_ids for result in results)
        == baseline["team_1_wins"]
    )
    assert sum(not result.decided for result in results) == baseline["undecided"]
    assert np.isclose(
        np.mean([result.ticks for result in results]),
        baseline["mean_ticks"],
    )


def _run_micro(matrix, *, bounds=(0.0, 10.0, 0.0, 10.0), terrain=None, **rule_args):
    rule_args.setdefault("line_of_sight", False)
    rule_args.setdefault("collision", False)
    rule_args.setdefault("max_ticks", 1)
    if terrain is None:
        terrain = bsm.Terrain(bounds, 1.0, None).generate()
    return simulate_tactical(
        matrix,
        terrain,
        rules=bsm.BattleRules(**rule_args),
        streams=RandomStreams.from_seed(1),
        scenario_id="micro",
        simulator_version=bsm.__version__,
    )


def _shot_chances(run) -> dict[int, float]:
    return {
        event.actor_id: event.value
        for event in run.result.events
        if event.kind == "shot" and event.value is not None
    }


def test_shot_is_allowed_exactly_at_range_and_not_beyond():
    """Claim: effective range is inclusive (docs/simulation-rules.md: hit chance is
    halved, not zero, at the range limit). Distance 5 with range 5 gives
    1 * (1 - 0.5 * 5 / 5) = 0.5. Rejects `distance >= range` and `> range + eps`.
    Non-goal: movement toward the range edge.
    """
    on_edge = _spatial_matrix()
    on_edge["range"] = 5
    on_edge["x"] = [1, 6]
    chances = _shot_chances(_run_micro(on_edge))
    assert set(chances) == {10, 20}
    assert all(np.isclose(value, 0.5) for value in chances.values())

    beyond = on_edge.copy()
    beyond["x"] = [1, 6.01]
    assert _shot_chances(_run_micro(beyond)) == {}


def test_hit_chance_uses_target_dodge_not_actor_dodge():
    """Claim: chance = acc * (1 - target dodge) * (1 - 0.5 * d / range)
    (docs/simulation-rules.md). Hand values, d=4, range=8, factor 0.75:
    A(dodge .25) shoots B(dodge .5): 1 * 0.5 * 0.75 = 0.375;
    B shoots A: 1 * 0.75 * 0.75 = 0.5625. Rejects using the shooter's own dodge.
    """
    matrix = _spatial_matrix()
    matrix["range"] = 8
    matrix["x"] = [1, 5]
    matrix["dodge"] = [0.25, 0.5]
    chances = _shot_chances(_run_micro(matrix))

    assert np.isclose(chances[10], 0.375)
    assert np.isclose(chances[20], 0.5625)


def test_armor_absorbs_up_to_its_value_and_overflow_reaches_hp():
    """Claim: armor absorbs damage first, the excess goes to HP
    (docs/simulation-rules.md). Same position gives chance 1. Damage 8 on armor 5:
    armor 0, hp 100 - 3 = 97. Rejects a full-hit absorb (hp stays 100) and a
    discarded overflow. Non-goal: multiple hits in one tick.
    """
    matrix = _spatial_matrix()
    matrix["x"] = [5, 5]
    matrix["range"] = 20
    matrix["armor"] = [0, 5]
    matrix["dmg"] = [8, 0]
    result = _run_micro(matrix).result

    defender = next(team for team in result.teams if team.team_id == 1)
    assert defender.remaining_armor == 0
    assert defender.remaining_hp == 97


def test_height_difference_scales_damage_and_is_floored_at_zero():
    """Claim: damage = dmg * ((z_i - z_j) / 2 + 1), floored at 0 in rules v1
    (docs/simulation-rules.md). Attacker on z=4 vs target on z=0, dmg 2:
    2 * (4/2 + 1) = 6; reverse raw factor is (-4/2 + 1) = -1 -> 0.
    Range 1e6 makes hit chance ~1 for the fixed seed. Rejects swapped z and a
    missing floor.
    """
    matrix = _spatial_matrix()
    matrix["range"] = 1e6
    matrix["dmg"] = 2
    matrix["x"] = [2, 9]
    terrain = bsm.Terrain((0.0, 10.0, 0.0, 10.0), 1.0, "grid")
    terrain._Z = np.zeros((10, 10))
    terrain._Z[:5, :] = 4
    run = _run_micro(matrix, terrain=terrain)

    hits = {
        event.actor_id: event.value
        for event in run.result.events
        if event.kind == "hit"
    }
    assert hits == {10: 6.0, 20: 0.0}


def test_unobstructed_line_of_sight_allows_shots():
    """Claim: line_of_sight=True only blocks when terrain intervenes; the positive
    case on flat terrain still fires. Rejects an always-blocked LOS check.
    """
    chances = _shot_chances(_run_micro(_spatial_matrix(), line_of_sight=True))

    assert set(chances) == {10, 20}


def test_equal_distance_target_tie_break_uses_stable_id_not_array_order():
    """Claim: equidistant enemies are tie-broken by stable ID
    (docs/simulation-rules.md). Enemy IDs appear in the array as [30, 20] and as
    [20, 30]: both must choose 20, so neither first-in-array nor last-in-array
    can produce the answer by accident.
    """
    for enemy_ids in ([30, 20], [20, 30]):
        matrix = bsm.Battle._generate_M(3)
        matrix["stable_id"] = [10, *enemy_ids]
        matrix["team"] = [0, 1, 1]
        matrix["target"] = [0, 0, 0]
        matrix["hp"] = 100
        matrix["range"] = 1
        matrix["attack_interval"] = 1
        matrix["radius"] = 0.1
        matrix["x"] = [5, 7, 3]
        matrix["y"] = [5, 5, 5]
        run = _run_micro(matrix)

        chosen = [
            event.target_id
            for event in run.result.events
            if event.kind == "target" and event.actor_id == 10
        ]
        assert chosen == [20], enemy_ids


def _idle_matrix() -> np.ndarray:
    matrix = _spatial_matrix()
    matrix["range"] = 1
    matrix["x"] = [1, 9]
    return matrix


def test_stalemate_triggers_at_exactly_stalemate_ticks():
    """Claim: stalemate after `stalemate_ticks` ticks without change
    (docs/simulation-rules.md). Units are out of range and static, so ticks == 3.
    Rejects `>` instead of `>=`.
    """
    result = _run_micro(_idle_matrix(), max_ticks=100, stalemate_ticks=3).result

    assert result.termination_reason == bsm.TerminationReason.STALEMATE
    assert result.ticks == 3


def test_stalemate_has_priority_over_timeout_on_the_same_tick():
    """Claim: when conditions coincide, the listed order wins and timeout is last
    (docs/simulation-rules.md, Termination And Outcome).
    """
    same_tick = _run_micro(_idle_matrix(), max_ticks=5, stalemate_ticks=5).result
    timeout_first = _run_micro(_idle_matrix(), max_ticks=4, stalemate_ticks=5).result

    assert same_tick.termination_reason == bsm.TerminationReason.STALEMATE
    assert same_tick.ticks == 5
    assert timeout_first.termination_reason == bsm.TerminationReason.TIMEOUT
    assert timeout_first.ticks == 4


def test_objective_is_won_exactly_at_capture_ticks():
    """Claim: sole occupation for capture_ticks ticks wins. Capture 3 gives
    ticks == 3 and winner (0,). Rejects `>` instead of `>=` on progress.
    """
    run = _run_micro(
        _idle_matrix(),
        max_ticks=100,
        objectives=(bsm.ObjectiveZone(1, 5, 0.5, 3),),
    )

    assert run.result.termination_reason == bsm.TerminationReason.OBJECTIVE
    assert run.result.winner_team_ids == (0,)
    assert run.result.ticks == 3


def test_keyed_generators_are_separated_by_subsystem_name():
    """Claim: the same entity key in different subsystems gives different draws,
    and the same (name, key) is reproducible. Rejects a digest that drops the
    name, which would couple targeting and hit.
    """
    streams = RandomStreams.from_seed(7)
    hit = streams.keyed_generator("hit", "3:10").random(4)
    targeting = streams.keyed_generator("targeting", "3:10").random(4)

    assert not np.array_equal(hit, targeting)
    assert np.array_equal(hit, streams.keyed_generator("hit", "3:10").random(4))


def test_for_trial_varies_only_the_requested_subsystems():
    """Claim: randomized={'combat'} changes combat streams per trial and fixes the
    others at the root seed; randomized={'placement'} does the opposite
    (docs/model-contract.md, Random Streams).
    """

    def draw(trial_seed: int, randomized: set[str], name: str) -> list[float]:
        streams = RandomStreams.for_trial(
            root_seed=1, trial_seed=trial_seed, randomized=randomized
        )
        return streams.keyed_generator(name, "k").random(3).tolist()

    assert draw(2, {"combat"}, "hit") != draw(3, {"combat"}, "hit")
    assert draw(2, {"combat"}, "targeting") != draw(3, {"combat"}, "targeting")
    assert draw(2, {"combat"}, "placement") == draw(3, {"combat"}, "placement")
    assert draw(2, {"placement"}, "hit") == draw(3, {"placement"}, "hit")
    assert draw(2, {"placement"}, "placement") != draw(3, {"placement"}, "placement")


def test_battle_rules_reject_a_version_other_than_the_code_constant():
    """Claim: result rules_version is provenance of the rules actually run, so
    BattleRules refuses any other version (docs/current-spec.md, Battle `rules`).
    Rejects relabelling a run through the Python API.
    """
    assert bsm.BattleRules().version == "1.2"
    for bad in ("9.9", "", "1.0", "1.1", "1.2.0"):
        try:
            bsm.BattleRules(version=bad)
        except ValueError as error:
            assert "version" in str(error)
        else:
            raise AssertionError(f"version {bad!r} was accepted")


def _stochastic_baseline_results(seeds: int) -> list:
    database = {
        "Name": ["Red", "Blue"],
        "Allegiance": ["A", "B"],
        "HP": [30, 30],
        "Armor": [0, 0],
        "Damage": [10, 10],
        "Accuracy": [60, 60],
        "Miss": [20, 20],
        "Movement Speed": [1, 1],
        "Range": [3, 3],
        "Attack Interval": [1, 1],
        "Radius": [0.3, 0.3],
    }
    results = []
    for seed in range(seeds):
        battle = bsm.Battle(
            database,
            bounds=(-10.0, 10.0, -10.0, 10.0),
            use_tqdm=False,
            seed=seed,
            rules=bsm.BattleRules(max_ticks=40),
        )
        battle.create_army(
            [
                bsm.Composite("Red", 3, pos_dist=bsm.Sampling("uniform", -8, -2)),
                bsm.Composite("Blue", 3, pos_dist=bsm.Sampling("uniform", 2, 8)),
            ]
        )
        battle.simulate()
        assert battle.result_ is not None
        results.append(battle.result_)
    return results


def test_tactical_v1_stochastic_baseline_distribution():
    """Change detector for a non-degenerate scenario (3v3 symmetric units, random
    placement and hits). 32 fixed seeds (0..31); win/undecided/termination counts
    must match exactly, mean_ticks within np.isclose defaults. Complements the
    duel baseline, whose placement is fixed. Not evidence of tactical validity
    (docs/validation-plan.md). If the rules intentionally change, bump
    RULES_VERSION and regenerate tests/baselines/tactical-v1-stochastic.json.
    """
    baseline_path = Path(__file__).parent / "baselines" / "tactical-v1-stochastic.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert baseline["rules_version"] == RULES_VERSION
    results = _stochastic_baseline_results(baseline["seeds"])

    # The scenario must stay informative: both teams win, several end reasons and
    # many distinct durations. Guards against the baseline degenerating again.
    assert {result.winner_team_ids for result in results} >= {(0,), (1,), ()}
    assert len({result.termination_reason for result in results}) >= 3
    assert len({result.ticks for result in results}) >= 8

    assert sum(0 in r.winner_team_ids for r in results) == baseline["team_0_wins"]
    assert sum(1 in r.winner_team_ids for r in results) == baseline["team_1_wins"]
    assert sum(not r.decided for r in results) == baseline["undecided"]
    reasons: dict[str, int] = {}
    for result in results:
        key = result.termination_reason.value
        reasons[key] = reasons.get(key, 0) + 1
    assert reasons == baseline["termination_reasons"]
    assert np.isclose(np.mean([r.ticks for r in results]), baseline["mean_ticks"])


def test_battle_rules_has_no_cover_hit_multiplier():
    """Claim: the unused rules-level cover multiplier is gone (docs/simulation-rules.md
    Version History 1.1); only per-cover hit_multiplier affects hit chance.
    """
    import dataclasses

    names = {field.name for field in dataclasses.fields(bsm.BattleRules)}

    assert "cover_hit_multiplier" not in names
    try:
        bsm.BattleRules(cover_hit_multiplier=0.1)  # type: ignore[call-arg]  # removed on purpose
    except TypeError:
        pass
    else:
        raise AssertionError("cover_hit_multiplier was accepted")


def _custom_terrain(bounds: tuple[float, float, float, float], res: float, height_fn):
    terrain = bsm.Terrain(bounds, res=res, form="grid")
    xmin, xmax, ymin, ymax = bounds
    nx = int(round((xmax - xmin) / res))
    ny = int(round((ymax - ymin) / res))
    xs = np.linspace(xmin, xmax, nx, dtype=np.float64)
    ys = np.linspace(ymin, ymax, ny, dtype=np.float64)
    x_grid, y_grid = np.meshgrid(xs, ys, indexing="ij")
    terrain._Z = np.asarray(height_fn(x_grid, y_grid), dtype=np.float64)
    return terrain


def _run_battle_on_custom_terrain(battle: bsm.Battle, terrain: bsm.Terrain):
    """Run Battle._presim + simulate_tactical without regenerating terrain._Z."""
    battle.apply_terrain(terrain)
    streams = RandomStreams.from_seed(battle.seed)
    battle._presim(streams, battle.rules)
    assert battle.M_ is not None
    run = simulate_tactical(
        battle.M_,
        terrain,
        rules=battle.rules,
        streams=streams,
        scenario_id=battle._scenario_id(battle.rules),
        simulator_version=bsm.__version__,
    )
    return run.frames, run.result, battle.M_


def test_los_reposition_sidesteps_pillar_to_clear_sightline():
    """Claim: in rules 1.2, an in-range unit with blocked LOS sidesteps/diagonally
    moves to clear LOS and fires in the same tick (docs/simulation-rules.md).
    Hand-derived micro scenario: narrow pillar at x,y in [4.5, 5.5]; Red at (3,5)
    with speed=1.5 reaches diagonal (4.06, 5±1.06) which clears the pillar in 1 step.
    Detects: standing still on blocked LOS (v1.1), or preferring distance over LOS.
    """
    database = {
        "Name": ["Red", "Blue"],
        "Allegiance": ["A", "B"],
        "HP": [40, 40],
        "Armor": [0, 0],
        "Damage": [10, 10],
        "Accuracy": [100, 100],
        "Miss": [0, 0],
        "Movement Speed": [1.5, 0.0],
        "Range": [6.0, 6.0],
        "Attack Interval": [1, 1],
        "Radius": [0.2, 0.2],
    }

    def pillar(x, y):
        return np.where((x >= 4.5) & (x <= 5.5) & (y >= 4.5) & (y <= 5.5), 2.0, 0.0)

    battle = bsm.Battle(
        database,
        bounds=(0.0, 10.0, 0.0, 10.0),
        use_tqdm=False,
        seed=0,
        rules=bsm.BattleRules(max_ticks=5, line_of_sight=True),
    )
    battle.create_army(
        [
            bsm.Composite("Red", 1, initial_positions=((3.0, 5.0),)),
            bsm.Composite("Blue", 1, initial_positions=((7.0, 5.0),)),
        ]
    )
    terrain = _custom_terrain((0.0, 10.0, 0.0, 10.0), 0.25, pillar)
    frames, result, _ = _run_battle_on_custom_terrain(battle, terrain)
    # Tick 1: Red moves diagonally off y=5.0 to clear the pillar and fires.
    assert abs(float(frames[1]["y"][0]) - 5.0) > 0.5
    assert float(frames[1]["x"][0]) > 3.5
    assert result.teams[0].shots >= 1
    assert result.termination_reason != bsm.TerminationReason.STALEMATE


def test_los_reposition_reduces_obstruction_toward_saddle():
    """Claim: when no 1-step move clears LOS, the unit moves toward smaller
    maximum terrain obstruction (docs/simulation-rules.md).
    Hand-derived micro scenario: thick wall x in [4, 6] with low saddle at y > 5.0
    (z=0.6) and high ridge at y <= 5.0 (z=3.0). From (2.5, 6.0) to (7.5, 5.0),
    y across x in [4, 6] stays in [5.3, 5.7] (grid sample y >= 5.128 > 5.0,
    max_obstruction=0.55 vs 2.95), so Red at (2.5, 5.0) must move toward +y.
    Detects: ignoring max_obstruction and always stepping straight forward.
    """
    database = {
        "Name": ["Red", "Blue"],
        "Allegiance": ["A", "B"],
        "HP": [50, 50],
        "Armor": [0, 0],
        "Damage": [10, 10],
        "Accuracy": [100, 100],
        "Miss": [0, 0],
        "Movement Speed": [1.0, 0.0],
        "Range": [6.0, 6.0],
        "Attack Interval": [1, 1],
        "Radius": [0.2, 0.2],
    }

    def ridge_with_saddle(x, y):
        in_wall = (x >= 4.0) & (x <= 6.0)
        return np.where(in_wall, np.where(y > 5.0, 0.6, 3.0), 0.0)

    battle = bsm.Battle(
        database,
        bounds=(0.0, 10.0, 0.0, 10.0),
        use_tqdm=False,
        seed=0,
        rules=bsm.BattleRules(max_ticks=2, line_of_sight=True),
    )
    battle.create_army(
        [
            bsm.Composite("Red", 1, initial_positions=((2.5, 5.0),)),
            bsm.Composite("Blue", 1, initial_positions=((7.5, 5.0),)),
        ]
    )
    terrain = _custom_terrain((0.0, 10.0, 0.0, 10.0), 0.25, ridge_with_saddle)
    frames, _, _ = _run_battle_on_custom_terrain(battle, terrain)
    assert float(frames[1]["y"][0]) > 5.5


def test_los_reposition_registration_order_invariant_and_stable_id_tiebreak():
    """Claim: LOS reposition is independent of Composite registration order and
    breaks exact left/right ties using stable_id parity (not array index or y).
    """
    database = {
        "Name": ["Red", "Blue"],
        "Allegiance": ["A", "B"],
        "HP": [40, 40],
        "Armor": [0, 0],
        "Damage": [10, 10],
        "Accuracy": [100, 100],
        "Miss": [0, 0],
        "Movement Speed": [1.5, 1.5],
        "Range": [6.0, 6.0],
        "Attack Interval": [1, 1],
        "Radius": [0.2, 0.2],
    }

    def sym_pillar(x, y):
        return np.where((x >= 4.5) & (x <= 5.5) & (y >= 4.5) & (y <= 5.5), 2.0, 0.0)

    def run_order(composites):
        battle = bsm.Battle(
            database,
            bounds=(0.0, 10.0, 0.0, 10.0),
            use_tqdm=False,
            seed=0,
            rules=bsm.BattleRules(max_ticks=10, line_of_sight=True),
        )
        battle.create_army(composites)
        terrain = _custom_terrain((0.0, 10.0, 0.0, 10.0), 0.25, sym_pillar)
        return _run_battle_on_custom_terrain(battle, terrain)

    comp_r = bsm.Composite("Red", 1, initial_positions=((3.0, 5.0),))
    comp_b = bsm.Composite("Blue", 1, initial_positions=((7.0, 5.0),))
    frames_ab, res_ab, m_ab = run_order([comp_r, comp_b])
    frames_ba, res_ba, _ = run_order([comp_b, comp_r])

    assert res_ab.scenario_id == res_ba.scenario_id
    assert res_ab.winner_team_ids == res_ba.winner_team_ids
    assert res_ab.ticks == res_ba.ticks
    assert res_ab.teams == res_ba.teams
    assert res_ab.events == res_ba.events

    # Verify stable_id parity determines the +n (left = +y for +x heading) vs -n side.
    red_stable_id = int(m_ab["stable_id"][0])
    expected_sign = 1.0 if (red_stable_id & 1) == 0 else -1.0
    assert (float(frames_ab[1]["y"][0]) - 5.0) * expected_sign > 0.5


def test_los_reposition_respects_disabled_los_and_zero_speed():
    """Claim: LOS reposition does not fire when line_of_sight=False, and speed=0
    stays stationary without error.
    """
    database = {
        "Name": ["Red", "Blue"],
        "Allegiance": ["A", "B"],
        "HP": [40, 40],
        "Armor": [0, 0],
        "Damage": [10, 10],
        "Accuracy": [100, 100],
        "Miss": [0, 0],
        "Movement Speed": [1.5, 0.0],
        "Range": [6.0, 6.0],
        "Attack Interval": [1, 1],
        "Radius": [0.2, 0.2],
    }

    def pillar(x, y):
        return np.where((x >= 4.5) & (x <= 5.5) & (y >= 4.5) & (y <= 5.5), 2.0, 0.0)

    terrain = _custom_terrain((0.0, 10.0, 0.0, 10.0), 0.25, pillar)

    # line_of_sight=False: Red stays at (3.0, 5.0) and shoots directly.
    b_nolos = bsm.Battle(
        database,
        bounds=(0.0, 10.0, 0.0, 10.0),
        use_tqdm=False,
        seed=0,
        rules=bsm.BattleRules(max_ticks=2, line_of_sight=False),
    )
    b_nolos.create_army(
        [
            bsm.Composite("Red", 1, initial_positions=((3.0, 5.0),)),
            bsm.Composite("Blue", 1, initial_positions=((7.0, 5.0),)),
        ]
    )
    frames_nolos, _, _ = _run_battle_on_custom_terrain(b_nolos, terrain)
    assert np.isclose(float(frames_nolos[1]["x"][0]), 3.0)
    assert np.isclose(float(frames_nolos[1]["y"][0]), 5.0)

    # speed=0 for both units with LOS blocked -> stationary stalemate, no crash.
    db_static = {**database, "Movement Speed": [0.0, 0.0]}
    b_static = bsm.Battle(
        db_static,
        bounds=(0.0, 10.0, 0.0, 10.0),
        use_tqdm=False,
        seed=0,
        rules=bsm.BattleRules(max_ticks=10, stalemate_ticks=3, line_of_sight=True),
    )
    b_static.create_army(
        [
            bsm.Composite("Red", 1, initial_positions=((3.0, 5.0),)),
            bsm.Composite("Blue", 1, initial_positions=((7.0, 5.0),)),
        ]
    )
    _, res_static, _ = _run_battle_on_custom_terrain(b_static, terrain)
    assert res_static.termination_reason == bsm.TerminationReason.STALEMATE
    assert res_static.teams[0].shots == 0


def test_los_reposition_breaks_stalemate_on_chokepoint_and_ridge():
    """Regression: chokepoint_ood and ridge_flank stalled with stalemate under
    rules 1.1 on these placements; rules 1.2 must engage (shots > 0, non-stalemate).
    """
    from experiments.surrogate_v1.placement_grid import (
        DiscretePlacement,
        default_placement_grid,
    )
    from experiments.surrogate_v1.runner import evaluate_placement_trial
    from experiments.surrogate_v1.terrains import generate_terrain_instance

    grid = default_placement_grid()
    cases = (
        ("chokepoint_ood", DiscretePlacement((0, 21), (12, 7))),
        ("ridge_flank", DiscretePlacement((3, 15), (12, 7))),
    )
    for family, placement in cases:
        terrain = generate_terrain_instance(family, 0)
        result = evaluate_placement_trial(
            terrain, placement, combat_seed=1000, grid=grid, max_ticks=80
        )
        total_shots = sum(team.shots for team in result.teams)
        assert total_shots > 0, f"{family} had 0 shots under rules 1.2"
        assert result.termination_reason != bsm.TerminationReason.STALEMATE
