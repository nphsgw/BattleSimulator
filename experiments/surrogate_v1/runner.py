"""Deterministic fixed-terrain trial evaluation and parallel batch export (Schema 2.0)."""

from __future__ import annotations

import hashlib
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

import battlesim as bsm
from battlesim._version import __version__
from battlesim.contracts import (
    DATASET_SCHEMA_VERSION,
    RESULT_SCHEMA_VERSION,
    RULES_VERSION,
    BattleResult,
    BattleRules,
)
from battlesim.dataset import (
    export_results,
    read_table,
    result_to_record,
    terrain_archive_path,
)
from battlesim.randomness import RandomStreams
from battlesim.simulation._tactical import simulate_tactical
from experiments.surrogate_v1.config import (
    DEFAULT_UNITS_2V2,
    UnitRoleSpec,
)
from experiments.surrogate_v1.placement_grid import (
    DiscretePlacement,
    PlacementGrid,
    default_placement_grid,
)
from experiments.surrogate_v1.terrains import (
    InterventionSpec,
    TerrainFamily,
    TerrainInstance,
    apply_intervention,
    generate_terrain_instance,
)


@dataclass(frozen=True)
class EvaluationTask:
    """Picklable specification for one fixed-terrain combat trial."""

    terrain_family: TerrainFamily
    terrain_seed: int
    placement: DiscretePlacement
    combat_seed: int
    scenario_family: str
    intervention: InterventionSpec | None = None
    max_ticks: int = 60
    stalemate_ticks: int = 20


def evaluate_placement_trial(
    terrain: TerrainInstance,
    placement: DiscretePlacement,
    combat_seed: int,
    *,
    grid: PlacementGrid | None = None,
    units: tuple[UnitRoleSpec, ...] = DEFAULT_UNITS_2V2,
    max_ticks: int = 60,
    stalemate_ticks: int = 20,
    record_events: bool = False,
) -> BattleResult:
    """Run one deterministic combat trial on a fixed terrain and discrete placement."""
    selected_grid = (
        default_placement_grid(terrain.spec.bounds) if grid is None else grid
    )
    armies = placement.to_armies(selected_grid, units)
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

    # Inject fixed height array without altering rules version 1.1 combat semantics.
    battle.T_._Z = np.array(terrain.height_map, dtype=np.float64, copy=True)

    payload = battle._normalized_scenario(rules)
    payload["terrain_spec"] = terrain.metadata_dict()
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


def _worker_evaluate_chunk(
    chunk: list[EvaluationTask],
) -> list[tuple[str, BattleResult]]:
    """Worker entrypoint with per-process terrain caching."""
    terrain_cache: dict[tuple[TerrainFamily, int, str | None], TerrainInstance] = {}
    grid = default_placement_grid()
    outputs: list[tuple[str, BattleResult]] = []
    for task in chunk:
        base_key = (task.terrain_family, task.terrain_seed, None)
        if base_key not in terrain_cache:
            terrain_cache[base_key] = generate_terrain_instance(
                task.terrain_family, task.terrain_seed
            )
        terrain = terrain_cache[base_key]
        if task.intervention is not None:
            int_key = (
                task.terrain_family,
                task.terrain_seed,
                task.intervention.intervention_id,
            )
            if int_key not in terrain_cache:
                terrain_cache[int_key] = apply_intervention(terrain, task.intervention)
            terrain = terrain_cache[int_key]
        result = evaluate_placement_trial(
            terrain,
            task.placement,
            task.combat_seed,
            grid=grid,
            max_ticks=task.max_ticks,
            stalemate_ticks=task.stalemate_ticks,
        )
        outputs.append((task.scenario_family, result))
    return outputs


def run_parallel_evaluations(
    tasks: Sequence[EvaluationTask],
    *,
    output: str | Path | None = None,
    max_workers: int = 8,
    chunk_size: int = 32,
    manifest_extra: Mapping[str, Any] | None = None,
) -> tuple[pd.DataFrame, tuple[BattleResult, ...]]:
    """Evaluate tasks deterministically (parallel or serial) and optionally export Schema 2.0."""
    if not tasks:
        return pd.DataFrame(), ()
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")

    chunks = [list(tasks[i : i + chunk_size]) for i in range(0, len(tasks), chunk_size)]
    pairs: list[tuple[str, BattleResult]] = []
    if max_workers == 1 or len(chunks) == 1:
        for chunk in chunks:
            pairs.extend(_worker_evaluate_chunk(chunk))
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for chunk_result in pool.map(_worker_evaluate_chunk, chunks):
                pairs.extend(chunk_result)

    # Deduplicate by trial_id and order canonically so parallel == serial bit-for-bit.
    by_trial: dict[str, tuple[str, BattleResult]] = {}
    for family, result in pairs:
        by_trial.setdefault(result.trial_id, (family, result))
    ordered = sorted(
        by_trial.values(), key=lambda item: (item[1].scenario_id, item[1].trial_id)
    )
    results = tuple(result for _, result in ordered)
    family_map = {result.scenario_id: family for family, result in ordered}

    if output is not None:
        path = Path(output)
        frame = export_results(
            results,
            path,
            scenario_families=family_map,
            include_events=False,
        )
        manifest_path = path.with_suffix(path.suffix + ".manifest.json")
        manifest_record: dict[str, Any] = {
            "schema_version": DATASET_SCHEMA_VERSION,
            "result_schema_version": RESULT_SCHEMA_VERSION,
            "rules_version": RULES_VERSION,
            "simulator_version": __version__,
            "package_environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
            "scenario_families": sorted(set(family_map.values())),
            "rows": len(frame),
            "terrain_file": terrain_archive_path(path).name,
            "events_file": None,
            **({} if manifest_extra is None else dict(manifest_extra)),
        }
        manifest_path.write_text(
            json.dumps(manifest_record, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return read_table(path), results

    frame = pd.DataFrame(
        [result_to_record(result, scenario_family=family) for family, result in ordered]
    )
    return frame, results
