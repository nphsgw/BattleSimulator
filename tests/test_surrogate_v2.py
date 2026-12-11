"""Tests for surrogate v2 3v3 team-0 placement grid, fixed enemy defense, and metrics."""

from __future__ import annotations

import numpy as np
import pytest

from battlesim.contracts import BattleResult, TeamResult, TerminationReason
from experiments.surrogate_v1.terrains import generate_terrain_instance
from experiments.surrogate_v2.config import INITIAL_TEAM_DURABILITY_3V3
from experiments.surrogate_v2.metrics import aggregate_candidate_objectives_v2
from experiments.surrogate_v2.placement_grid import (
    Team0Placement,
    default_placement_grid_v2,
    placement_v2_to_grid_tensor,
    repair_team0_placement,
    sample_feasible_team0_placements,
    select_fixed_team1_indices,
)
from experiments.surrogate_v2.runner import evaluate_team0_trial


def test_v2_grid_and_team0_placement_validation() -> None:
    """3v3 grid has 36 cells/side (42,840 ordered triples) and rejects duplicates/bools."""
    grid = default_placement_grid_v2()
    assert grid.team0_count == 36
    assert grid.team1_count == 36
    assert grid.search_space_size == 36 * 35 * 34

    valid = Team0Placement((0, 7, 14))
    valid.validate(grid)

    with pytest.raises(ValueError, match="same cell"):
        Team0Placement((2, 2, 5)).validate(grid)
    with pytest.raises(ValueError, match="out of range"):
        Team0Placement((0, 1, 36)).validate(grid)
    with pytest.raises(ValueError, match="out of range"):
        Team0Placement((True, 1, 2)).validate(grid)

    repaired = repair_team0_placement((35, 35, 35), grid)
    assert repaired == Team0Placement((35, 0, 1))

    samples = sample_feasible_team0_placements(grid, 10, np.random.default_rng(7))
    assert len(samples) == 10
    assert len({p.key() for p in samples}) == 10


def test_v2_fixed_enemy_defense_is_deterministic_and_runs() -> None:
    """Fixed Team 1 defense is deterministic, unique, and produces valid rules-1.2 trials."""
    grid = default_placement_grid_v2()
    terrain = generate_terrain_instance("valley_scattered_cover", 0)
    t1_a = select_fixed_team1_indices(terrain, grid)
    t1_b = select_fixed_team1_indices(terrain, grid)
    assert t1_a == t1_b
    assert len(set(t1_a)) == 3

    placement = Team0Placement((5, 12, 20))
    tensor = placement_v2_to_grid_tensor(placement, t1_a, grid, (40, 40))
    assert tensor.shape == (6, 40, 40)
    assert float(tensor.sum()) == pytest.approx(6.0)

    r1 = evaluate_team0_trial(terrain, placement, 1000, grid=grid, max_ticks=20)
    r2 = evaluate_team0_trial(terrain, placement, 1000, grid=grid, max_ticks=20)
    assert r1.rules_version == "1.2"
    assert r1.trial_id == r2.trial_id
    assert r1.winner_team_ids == r2.winner_team_ids


def test_v2_victory_grounded_objectives_hand_computed() -> None:
    """Defeat/undecided trials get worst-case secondary scores (no degenerate endpoints)."""

    def _res(
        tid: str,
        winners: tuple[int, ...],
        reason: TerminationReason,
        ticks: int,
        rem_hp: float,
        rem_armor: float,
        dmg_rec: float,
    ) -> BattleResult:
        return BattleResult(
            scenario_id="s",
            trial_id=tid,
            seed=0,
            simulator_version="0.4.0",
            rules_version="1.2",
            schema_version="1.0",
            ticks=ticks,
            termination_reason=reason,
            winner_team_ids=winners,
            first_contact_tick=1,
            teams=(
                TeamResult(
                    0,
                    3,
                    2 if winners == (0,) else 0,
                    rem_hp,
                    rem_armor,
                    "TeamA",
                    damage_dealt=100.0,
                    damage_received=dmg_rec,
                ),
                TeamResult(
                    1,
                    3,
                    0 if winners == (0,) else 2,
                    0.0 if winners == (0,) else 60.0,
                    0.0,
                    "TeamB",
                    damage_dealt=dmg_rec,
                    damage_received=100.0,
                ),
            ),
        )

    agg = aggregate_candidate_objectives_v2(
        [
            _res("w", (0,), TerminationReason.ELIMINATION, 20, 73.0, 0.0, 30.0),
            # Fast zero-damage objective loss: must get worst-case speed (-80) and preservation (0).
            _res("l", (1,), TerminationReason.OBJECTIVE, 10, 127.0, 19.0, 0.0),
        ],
        max_ticks=80,
        initial_durability=INITIAL_TEAM_DURABILITY_3V3,
    )
    assert agg["win_rate"] == pytest.approx(0.5)
    assert agg["decisive_speed"] == pytest.approx((-20.0 + -80.0) / 2.0)
    assert agg["victory_preservation"] == pytest.approx(
        (73.0 / INITIAL_TEAM_DURABILITY_3V3 + 0.0) / 2.0
    )
    assert agg["win_damage_avoided"] == pytest.approx(
        (-30.0 + -INITIAL_TEAM_DURABILITY_3V3) / 2.0
    )


def test_v2_dual_enemy_formations_and_nsga2_offspring() -> None:
    """North/South enemy formations are disjoint across y=5.0 and NSGA-II offspring are feasible."""
    from experiments.surrogate_v2.nsga2 import generate_offspring_v2
    from experiments.surrogate_v2.placement_grid import select_dual_enemy_formations

    grid = default_placement_grid_v2()
    terrain = generate_terrain_instance("ridge_flank", 0)
    north, south = select_dual_enemy_formations(terrain, grid)
    assert len(set(north)) == 3 and len(set(south)) == 3
    assert all(grid.team1_cells[i][1] > 5.0 for i in north)
    assert all(grid.team1_cells[i][1] < 5.0 for i in south)

    parents = sample_feasible_team0_placements(grid, 6, np.random.default_rng(11))
    objs = np.arange(12, dtype=float).reshape(6, 2)
    off_a = generate_offspring_v2(parents, objs, 8, grid, np.random.default_rng(99))
    off_b = generate_offspring_v2(parents, objs, 8, grid, np.random.default_rng(99))
    assert off_a == off_b
    for child in off_a:
        child.validate(grid)


def test_v2_frozen_config_roundtrip(tmp_path) -> None:
    """FrozenExperimentConfigV2 loads strictly from experiments/surrogate_v2/frozen_config.json."""
    from pathlib import Path

    from experiments.surrogate_v2.config import FrozenExperimentConfigV2

    frozen_path = (
        Path(__file__).resolve().parents[1]
        / "experiments"
        / "surrogate_v2"
        / "frozen_config.json"
    )
    loaded = FrozenExperimentConfigV2.load(frozen_path)
    assert loaded.rules_version == "1.2"
    copy_path = tmp_path / "copy.json"
    loaded.save(copy_path)
    assert FrozenExperimentConfigV2.load(copy_path) == loaded


def test_v2_features_shapes_and_finiteness() -> None:
    """v2 dual-formation spatial tensor (9, 40, 40) and 36-D aggregate vector are finite."""
    from experiments.surrogate_v2.features import build_batch_tensors_v2

    grid = default_placement_grid_v2()
    terrain = generate_terrain_instance("valley_scattered_cover", 0)
    placements = sample_feasible_team0_placements(grid, 4, np.random.default_rng(5))
    raw, pl, ana, agg = build_batch_tensors_v2(terrain, placements, grid)
    assert raw.shape == (4, 3, 40, 40)
    assert pl.shape == (4, 9, 40, 40)
    assert ana.shape == (4, 8, 40, 40)
    assert agg.shape == (4, 36)
    assert np.isfinite(raw).all() and np.isfinite(pl).all()
    assert np.isfinite(ana).all() and np.isfinite(agg).all()
    assert np.allclose(pl.sum(axis=(2, 3)), 1.0)


def test_v21_new_train_terrain_families_are_deterministic_and_finite() -> None:
    """v2.1 4 new training-only terrain families are deterministic, finite, and distinct."""
    from experiments.surrogate_v2.terrains_v21 import (
        V21_TRAIN_FAMILIES,
        generate_terrain_v21,
    )

    hashes = set()
    for fam in V21_TRAIN_FAMILIES:
        t1 = generate_terrain_v21(fam, 0)
        t2 = generate_terrain_v21(fam, 0)
        assert t1.height_map.shape == (40, 40)
        assert np.isfinite(t1.height_map).all()
        assert t1.height_sha256 == t2.height_sha256
        hashes.add(t1.height_sha256)
    assert len(hashes) == len(V21_TRAIN_FAMILIES)
