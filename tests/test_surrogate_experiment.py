"""Tests for Phase 0 surrogate experiment infrastructure (docs/research-background-and-hypotheses.md)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

import battlesim as bsm
from battlesim.contracts import BattleResult, TeamResult, TerminationReason
from experiments.surrogate_v1.analytical_value_map import (
    VALUE_MAP_CHANNEL_NAMES,
    compute_analytical_value_map,
    encode_raw_terrain,
)
from experiments.surrogate_v1.config import FrozenExperimentConfig
from experiments.surrogate_v1.features import extract_aggregate_features
from experiments.surrogate_v1.metrics import (
    additive_epsilon_indicator,
    aggregate_candidate_objectives,
    holm_adjust,
    hypervolume_2d,
    igd_plus,
    pareto_regret,
    spearman_rho,
    vargha_delaney_a12,
    wilcoxon_signed_rank_two_sided,
)
from experiments.surrogate_v1.nsga2 import (
    crowding_distance,
    fast_non_dominated_sort,
    generate_offspring,
    nsga2_select,
)
from experiments.surrogate_v1.placement_grid import (
    DiscretePlacement,
    default_placement_grid,
    repair_placement,
    sample_feasible_placements,
)
from experiments.surrogate_v1.runner import (
    EvaluationTask,
    evaluate_placement_trial,
    run_parallel_evaluations,
)
from experiments.surrogate_v1.seeds import SeedPlan, default_seed_plan
from experiments.surrogate_v1.terrains import (
    TERRAIN_FAMILIES,
    apply_intervention,
    build_h5_interventions,
    generate_terrain_instance,
)


def test_placement_grid_feasibility_and_repair() -> None:
    """§4.1: team-partitioned cells, no duplicate cells, deterministic repair."""
    grid = default_placement_grid()
    assert grid.team0_count == 25
    assert grid.team1_count == 25
    assert grid.search_space_size == (25 * 24) * (25 * 24)

    valid = DiscretePlacement((0, 1), (0, 1))
    valid.validate(grid)
    armies = valid.to_armies(grid)
    assert len(armies) == 4

    with pytest.raises(ValueError, match="same cell"):
        DiscretePlacement((3, 3), (0, 1)).validate(grid)
    with pytest.raises(ValueError, match="out of range"):
        DiscretePlacement((0, 25), (0, 1)).validate(grid)
    with pytest.raises(ValueError, match="out of range"):
        DiscretePlacement((True, 1), (0, 1)).validate(grid)

    repaired = repair_placement((4, 4, 24, 24), grid)
    repaired.validate(grid)
    assert repaired == DiscretePlacement((4, 5), (24, 0))

    samples = sample_feasible_placements(grid, 10, np.random.default_rng(7))
    assert len(samples) == 10
    assert len({p.key() for p in samples}) == 10


def test_seed_plan_enforces_disjoint_combat_pools() -> None:
    """§9.3 & §12.2: train, pilot, and hold-out combat seed pools cannot overlap."""
    plan = default_seed_plan(num_runs=36)
    assert len(plan.holdout_combat_seeds) == 64
    assert len(plan.optimization_run_seeds) == 36
    assert set(plan.train_combat_seeds).isdisjoint(plan.holdout_combat_seeds)
    assert set(plan.pilot_combat_seeds).isdisjoint(plan.holdout_combat_seeds)

    with pytest.raises(ValidationError, match="disjoint"):
        SeedPlan(
            pilot_combat_seeds=(1, 2, 3, 4),
            train_combat_seeds=(4, 5, 6, 7),
            holdout_combat_seeds=tuple(range(100, 120)),
            optimization_run_seeds=tuple(range(200, 236)),
        )


def test_terrain_families_and_h5_interventions() -> None:
    """§7 & §11: deterministic family generation and balanced 24 H5 interventions."""
    for families in TERRAIN_FAMILIES.values():
        for family in families:
            t1 = generate_terrain_instance(family, 0)
            t2 = generate_terrain_instance(family, 0)
            assert t1.height_map.shape == (40, 40)
            assert t1.height_map.dtype == np.float64
            assert np.isfinite(t1.height_map).all()
            assert t1.height_sha256 == t2.height_sha256

    interventions = build_h5_interventions()
    assert len(interventions) == 24
    counts = Counter(item.kind for item in interventions)
    assert counts == {"cover": 8, "high_ground": 8, "rough_slope": 8}

    base = generate_terrain_instance("valley_scattered_cover", 0)
    for item in interventions:
        derived = apply_intervention(base, item)
        assert derived.spec.intervention_id == item.intervention_id
        changed = (
            derived.height_sha256 != base.height_sha256 or derived.covers != base.covers
        )
        assert changed


def test_fixed_terrain_evaluation_and_parallel_schema2_export(tmp_path: Path) -> None:
    """§12.2: fixed terrain across CRN seeds, unique IDs across terrains, parallel == serial."""
    grid = default_placement_grid()
    placement = DiscretePlacement((2, 7), (2, 7))
    t_a = generate_terrain_instance("hills_cover", 0)
    t_b = generate_terrain_instance("ridge_flank", 0)

    r_a0 = evaluate_placement_trial(t_a, placement, 1000, grid=grid, max_ticks=15)
    r_a1 = evaluate_placement_trial(t_a, placement, 1001, grid=grid, max_ticks=15)
    r_b0 = evaluate_placement_trial(t_b, placement, 1000, grid=grid, max_ticks=15)

    assert r_a0.scenario_id == r_a1.scenario_id
    assert r_a0.scenario_id != r_b0.scenario_id
    assert r_a0.trial_id != r_a1.trial_id
    assert r_a0.trial_id != r_b0.trial_id
    assert r_a0.trial_input is not None and r_a1.trial_input is not None
    np.testing.assert_array_equal(r_a0.trial_input.terrain, t_a.height_map)
    np.testing.assert_array_equal(r_a1.trial_input.terrain, t_a.height_map)

    tasks = [
        EvaluationTask("hills_cover", 0, placement, s, "hills_cover", max_ticks=15)
        for s in (1000, 1001)
    ] + [
        EvaluationTask("ridge_flank", 0, placement, s, "ridge_flank", max_ticks=15)
        for s in (1000, 1001)
    ]
    serial_path = tmp_path / "serial.parquet"
    parallel_path = tmp_path / "parallel.parquet"
    df_serial, res_serial = run_parallel_evaluations(
        tasks, output=serial_path, max_workers=1, chunk_size=2
    )
    df_parallel, res_parallel = run_parallel_evaluations(
        tasks, output=parallel_path, max_workers=2, chunk_size=2
    )

    pd.testing.assert_frame_equal(df_serial, df_parallel)
    assert bsm.validate_results(res_serial) == ()
    assert bsm.validate_results(res_parallel) == ()
    assert bsm.validate_export(serial_path) == ()
    assert bsm.validate_export(parallel_path) == ()


def test_metrics_hand_computed_values() -> None:
    """§4.2, §9, §10: verify objective aggregation, HV, IGD+, regret, A12, and Holm."""

    def _fake_result(
        trial: str, winners: tuple[int, ...], reason: TerminationReason
    ) -> BattleResult:
        return BattleResult(
            scenario_id="s",
            trial_id=trial,
            seed=0,
            simulator_version="0.4.0",
            rules_version="1.1",
            schema_version="1.0",
            ticks=10,
            termination_reason=reason,
            winner_team_ids=winners,
            first_contact_tick=2,
            teams=(
                TeamResult(
                    0, 2, 1, 50.0, 5.0, "A", damage_dealt=40.0, damage_received=20.0
                ),
                TeamResult(
                    1, 2, 0, 0.0, 0.0, "B", damage_dealt=20.0, damage_received=40.0
                ),
            ),
        )

    agg = aggregate_candidate_objectives(
        [
            _fake_result("t0", (0,), TerminationReason.ELIMINATION),
            _fake_result("t1", (1,), TerminationReason.ELIMINATION),
            _fake_result("t2", (), TerminationReason.TIMEOUT),
            _fake_result("t3", (), TerminationReason.MUTUAL_DESTRUCTION),
        ],
        focal_team_id=0,
    )
    assert agg["win_rate"] == pytest.approx(0.25)
    assert agg["undecided_rate"] == pytest.approx(0.50)

    # Hand calculation: {(3,1), (2,2), (1,3)} over ref (0,0) has area 3 + 2 + 1 = 6.
    pts = np.array([[3.0, 1.0], [2.0, 2.0], [1.0, 3.0], [1.0, 1.0]])
    assert hypervolume_2d(pts, (0.0, 0.0)) == pytest.approx(6.0)

    ref = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert igd_plus(ref, ref) == pytest.approx(0.0)
    assert igd_plus(np.array([[0.5, 0.5]]), ref) == pytest.approx(0.5)
    assert additive_epsilon_indicator(np.array([[0.5, 0.5]]), ref) == pytest.approx(0.5)
    assert pareto_regret(
        ref, ref, norm_min=(0.0, 0.0), norm_max=(1.0, 1.0)
    ) == pytest.approx(0.0)
    assert (
        pareto_regret(
            np.array([[0.5, 0.5]]), ref, norm_min=(0.0, 0.0), norm_max=(1.0, 1.0)
        )
        > 0.0
    )

    assert spearman_rho([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert vargha_delaney_a12([10, 11, 12], [1, 2, 3]) == pytest.approx(1.0)
    assert vargha_delaney_a12([1, 2, 3], [1, 2, 3]) == pytest.approx(0.5)

    w = wilcoxon_signed_rank_two_sided(
        np.arange(1, 21, dtype=float), np.zeros(20, dtype=float)
    )
    assert w.p_value < 0.001
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx((0.03, 0.06, 0.06))


def test_nsga2_sorting_crowding_and_feasible_offspring() -> None:
    """NSGA-II ranks, crowding distances, and offspring feasibility are deterministic."""
    pts = np.array(
        [
            [3.0, 1.0],
            [2.0, 2.0],
            [1.0, 3.0],
            [1.0, 1.0],
            [0.5, 0.5],
        ]
    )
    fronts = fast_non_dominated_sort(pts)
    assert [set(f) for f in fronts] == [{0, 1, 2}, {3}, {4}]
    dist = crowding_distance(pts, fronts[0])
    assert np.isinf(dist[0]) and np.isinf(dist[2])
    assert dist[1] == pytest.approx(2.0)
    selected = nsga2_select(pts, 4)
    assert set(selected[:3]) == {0, 1, 2}
    assert selected[3] == 3

    grid = default_placement_grid()
    parents = sample_feasible_placements(grid, 6, np.random.default_rng(11))
    parent_objs = np.arange(12, dtype=float).reshape(6, 2)
    off_a = generate_offspring(parents, parent_objs, 5, grid, np.random.default_rng(99))
    off_b = generate_offspring(parents, parent_objs, 5, grid, np.random.default_rng(99))
    assert off_a == off_b
    assert len(off_a) == 5
    for child in off_a:
        child.validate(grid)


def test_frozen_config_json_roundtrip(tmp_path: Path) -> None:
    """FrozenExperimentConfig loads strictly from JSON files."""
    frozen_path = (
        Path(__file__).resolve().parents[1]
        / "experiments"
        / "surrogate_v1"
        / "frozen_config.json"
    )
    loaded = FrozenExperimentConfig.load(frozen_path)
    copy_path = tmp_path / "copy.json"
    loaded.save(copy_path)
    assert FrozenExperimentConfig.load(copy_path) == loaded


def test_analytical_value_map_anisotropy_and_feature_shapes() -> None:
    """§3 & §8.1: analytical value map has K=8 channels in [0,1] with anisotropic mobility."""
    terrain = generate_terrain_instance("asymmetric_highground", 0)
    raw = encode_raw_terrain(terrain)
    vmap = compute_analytical_value_map(terrain)
    assert raw.shape == (3, 40, 40)
    assert vmap.shape == (len(VALUE_MAP_CHANNEL_NAMES), 40, 40)
    assert vmap.shape[0] == 8
    assert np.isfinite(vmap).all()
    assert float(vmap.min()) >= 0.0 and float(vmap.max()) <= 1.0
    # Mobility ease is directional (uphill != downhill on non-flat terrain).
    assert not np.allclose(vmap[0], vmap[1])
    # Objective channel is non-zero on asymmetric_highground which has an ObjectiveZone.
    assert float(vmap[7].max()) == pytest.approx(1.0)

    grid = default_placement_grid()
    agg = extract_aggregate_features(terrain, DiscretePlacement((0, 1), (0, 1)), grid)
    assert agg.shape == (24,)
    assert np.isfinite(agg).all()
