"""Deterministic fixed-terrain 3v3 trial evaluation for surrogate v2."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from typing import Literal, Sequence

import numpy as np

import battlesim as bsm
from battlesim._version import __version__
from battlesim.contracts import BattleResult, BattleRules
from battlesim.randomness import RandomStreams
from battlesim.simulation._tactical import simulate_tactical
from experiments.surrogate_v1.config import UnitRoleSpec
from experiments.surrogate_v1.terrains import (
    InterventionSpec,
    TerrainFamily,
    TerrainInstance,
    apply_intervention,
    generate_terrain_instance,
)
from experiments.surrogate_v2.config import DEFAULT_UNITS_3V3
from experiments.surrogate_v2.placement_grid import (
    PlacementGridV2,
    Team0Placement,
    default_placement_grid_v2,
    select_dual_enemy_formations,
    select_fixed_team1_indices,
)

EnemyFormationKind = Literal["default", "north", "south"]


@dataclass(frozen=True)
class EvaluationTaskV2:
    """Picklable specification for one v2 fixed-terrain 3v3 combat trial."""

    terrain_family: TerrainFamily
    terrain_seed: int
    placement: Team0Placement
    combat_seed: int
    enemy_formation: EnemyFormationKind = "default"
    intervention: InterventionSpec | None = None
    max_ticks: int = 80
    stalemate_ticks: int = 25


def evaluate_team0_trial(
    terrain: TerrainInstance,
    placement: Team0Placement,
    combat_seed: int,
    *,
    grid: PlacementGridV2 | None = None,
    team1_indices: tuple[int, int, int] | None = None,
    units: tuple[UnitRoleSpec, ...] = DEFAULT_UNITS_3V3,
    max_ticks: int = 80,
    stalemate_ticks: int = 25,
    record_events: bool = False,
) -> BattleResult:
    """Run one deterministic 3v3 combat trial on fixed terrain with fixed enemy defense."""
    selected_grid = (
        default_placement_grid_v2(terrain.spec.bounds) if grid is None else grid
    )
    resolved_team1 = (
        select_fixed_team1_indices(terrain, selected_grid)
        if team1_indices is None
        else team1_indices
    )
    armies = placement.to_armies(selected_grid, resolved_team1, units)
    rules = BattleRules(
        max_ticks=max_ticks,
        stalemate_ticks=stalemate_ticks,
        covers=terrain.covers,
        objectives=terrain.objectives,
    )
    scenario = bsm.BattleScenario(
        armies=armies,
        units=tuple(role.to_unit_stats() for role in units),
        bounds=terrain.spec.bounds.as_tuple(),
        terrain="grid",
        terrain_resolution=terrain.spec.bounds.terrain_resolution,
        seed=combat_seed,
        family=terrain.spec.family,
        rules=rules,
    )
    battle = scenario.build(seed=combat_seed)
    streams = RandomStreams.from_seed(combat_seed)
    battle._presim(streams, rules)
    matrix = battle.M_
    assert matrix is not None

    battle.T_._Z = np.array(terrain.height_map, dtype=np.float64, copy=True)

    payload = battle._normalized_scenario(rules)
    payload["terrain_spec"] = terrain.metadata_dict()
    payload["fixed_team1_indices"] = list(resolved_team1)
    scenario_json = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    scenario_id = hashlib.sha256(scenario_json.encode()).hexdigest()

    trial_input = battle._trial_input(
        matrix,
        terrain.height_map,
        scenario_json,
        replayable=False,
        events_recorded=record_events,
    )
    run = simulate_tactical(
        matrix,
        battle.T_,
        rules=rules,
        streams=streams,
        scenario_id=scenario_id,
        simulator_version=__version__,
        record_events=record_events,
        randomized_subsystems=("combat",),
        scenario_features=battle._scenario_features(matrix, rules),
        team_labels={
            int(team): str(label) for team, label in battle.allegiances_.items()
        },
    )
    return replace(run.result, trial_input=trial_input)


def _resolve_formation(
    terrain: TerrainInstance,
    grid: PlacementGridV2,
    kind: EnemyFormationKind,
) -> tuple[int, int, int]:
    if kind == "default":
        return select_fixed_team1_indices(terrain, grid)
    north, south = select_dual_enemy_formations(terrain, grid)
    return north if kind == "north" else south


def _worker_chunk_v2(chunk: list[EvaluationTaskV2]) -> list[BattleResult]:
    terrain_cache: dict[tuple[TerrainFamily, int, str | None], TerrainInstance] = {}
    team1_cache: dict[
        tuple[TerrainFamily, int, EnemyFormationKind], tuple[int, int, int]
    ] = {}
    grid = default_placement_grid_v2()
    results: list[BattleResult] = []
    for task in chunk:
        base_key = (task.terrain_family, task.terrain_seed, None)
        if base_key not in terrain_cache:
            terrain_cache[base_key] = generate_terrain_instance(
                task.terrain_family, task.terrain_seed
            )
        base_terrain = terrain_cache[base_key]
        form_key = (task.terrain_family, task.terrain_seed, task.enemy_formation)
        if form_key not in team1_cache:
            team1_cache[form_key] = _resolve_formation(
                base_terrain, grid, task.enemy_formation
            )
        terrain = base_terrain
        team1 = team1_cache[form_key]
        if task.intervention is not None:
            int_key = (
                task.terrain_family,
                task.terrain_seed,
                task.intervention.intervention_id,
            )
            if int_key not in terrain_cache:
                terrain_cache[int_key] = apply_intervention(
                    base_terrain, task.intervention
                )
            terrain = terrain_cache[int_key]
        results.append(
            evaluate_team0_trial(
                terrain,
                task.placement,
                task.combat_seed,
                grid=grid,
                team1_indices=team1,
                max_ticks=task.max_ticks,
                stalemate_ticks=task.stalemate_ticks,
                record_events=False,
            )
        )
    return results


def run_parallel_v2_evaluations(
    tasks: Sequence[EvaluationTaskV2],
    *,
    max_workers: int = 8,
    chunk_size: int = 16,
) -> list[BattleResult]:
    """Execute v2 tasks in parallel with deterministic output ordering."""
    if not tasks:
        return []
    chunks = [list(tasks[i : i + chunk_size]) for i in range(0, len(tasks), chunk_size)]
    if max_workers <= 1 or len(chunks) == 1:
        out: list[BattleResult] = []
        for chunk in chunks:
            out.extend(_worker_chunk_v2(chunk))
        return out
    out = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for chunk_res in executor.map(_worker_chunk_v2, chunks):
            out.extend(chunk_res)
    return out
