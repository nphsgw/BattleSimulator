"""Phase 2a: Generate offline surrogate training/validation/test/OOD dataset (Schema 2.0)."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import battlesim as bsm
from battlesim.contracts import BattleResult
from experiments.surrogate_v1.config import FrozenExperimentConfig
from experiments.surrogate_v1.metrics import aggregate_candidate_objectives
from experiments.surrogate_v1.placement_grid import (
    DiscretePlacement,
    default_placement_grid,
    sample_feasible_placements,
)
from experiments.surrogate_v1.runner import EvaluationTask, run_parallel_evaluations
from experiments.surrogate_v1.seeds import default_seed_plan
from experiments.surrogate_v1.terrains import TERRAIN_FAMILIES, TerrainFamily

_ROOT = Path(__file__).resolve().parents[3]


def _instance_rng(
    partition: str, family: str, terrain_seed: int
) -> np.random.Generator:
    digest = hashlib.sha256(
        f"phase2_offline:{partition}:{family}:{terrain_seed}".encode()
    ).digest()[:8]
    return np.random.default_rng(int.from_bytes(digest, "little"))


def generate_offline_dataset(
    *,
    config_path: Path,
    output_dir: Path,
    train_candidates: int = 1600,
    eval_candidates: int = 400,
    instances_per_family: int = 2,
    combat_seeds_count: int = 8,
    max_workers: int = 8,
    resume: bool = True,
) -> Path:
    """Generate per-terrain Schema 2.0 datasets and an aggregated candidate summary."""
    t_start = time.perf_counter()
    cfg = FrozenExperimentConfig.load(config_path)
    grid = default_placement_grid(cfg.bounds)
    seed_plan = default_seed_plan(num_runs=cfg.primary.runs_per_condition)
    combat_seeds = seed_plan.train_combat_seeds[:combat_seeds_count]

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, object]] = []
    partitions: tuple[tuple[str, tuple[TerrainFamily, ...], int], ...] = (
        ("train", TERRAIN_FAMILIES["train"], train_candidates),
        ("validation", TERRAIN_FAMILIES["validation"], eval_candidates),
        ("test", TERRAIN_FAMILIES["test"], eval_candidates),
        ("ood", TERRAIN_FAMILIES["ood"], eval_candidates),
    )

    total_trials = 0
    for partition, families, n_candidates in partitions:
        part_dir = output_dir / partition
        part_dir.mkdir(parents=True, exist_ok=True)
        for family in families:
            for terrain_seed in range(instances_per_family):
                t0 = time.perf_counter()
                rng = _instance_rng(partition, family, terrain_seed)
                placements = sample_feasible_placements(
                    grid, n_candidates, rng, unique=True
                )
                placement_by_index = {
                    idx: placement for idx, placement in enumerate(placements)
                }
                table_path = part_dir / f"{family}_s{terrain_seed}.parquet"
                meta_path = part_dir / f"{family}_s{terrain_seed}.candidates.parquet"

                if resume and table_path.exists() and meta_path.exists():
                    issues = bsm.validate_export(table_path)
                    if not issues:
                        existing_meta = pd.read_parquet(meta_path)
                        if len(existing_meta) == n_candidates:
                            summary_rows.extend(existing_meta.to_dict(orient="records"))
                            total_trials += n_candidates * len(combat_seeds)
                            print(
                                f"[skip/resume] {partition}/{family}_s{terrain_seed} "
                                f"({n_candidates} candidates verified)"
                            )
                            continue

                tasks: list[EvaluationTask] = []
                scenario_to_order: dict[tuple[int, int, int, int], int] = {}
                for cand_idx, placement in placement_by_index.items():
                    scenario_to_order[placement.key()] = cand_idx
                    for combat_seed in combat_seeds:
                        tasks.append(
                            EvaluationTask(
                                terrain_family=family,
                                terrain_seed=terrain_seed,
                                placement=placement,
                                combat_seed=combat_seed,
                                scenario_family=f"{partition}_{family}",
                                max_ticks=cfg.max_ticks,
                                stalemate_ticks=cfg.stalemate_ticks,
                            )
                        )

                frame, results = run_parallel_evaluations(
                    tasks,
                    output=table_path,
                    max_workers=max_workers,
                    chunk_size=64,
                    manifest_extra={
                        "phase": "phase2_offline_surrogate",
                        "partition": partition,
                        "terrain_family": family,
                        "terrain_seed": terrain_seed,
                        "candidates": n_candidates,
                        "combat_seeds": list(combat_seeds),
                    },
                )
                export_issues = bsm.validate_export(table_path)
                result_issues = bsm.validate_results(results)
                if export_issues or result_issues:
                    raise RuntimeError(
                        f"Validation failed for {table_path}: "
                        f"export={export_issues}, results={result_issues}"
                    )

                by_scenario: dict[str, list[BattleResult]] = defaultdict(list)
                for res in results:
                    by_scenario[res.scenario_id].append(res)

                # Map each scenario_id back to its placement key from initial_units.
                cell_lookup_t0 = {
                    (round(x, 4), round(y, 4)): idx
                    for idx, (x, y) in enumerate(grid.team0_cells)
                }
                cell_lookup_t1 = {
                    (round(x, 4), round(y, 4)): idx
                    for idx, (x, y) in enumerate(grid.team1_cells)
                }

                inst_rows: list[dict[str, object]] = []
                for scenario_id, group in by_scenario.items():
                    sample_input = group[0].trial_input
                    assert sample_input is not None
                    coords_by_name = {
                        unit.unit: (round(unit.x, 4), round(unit.y, 4))
                        for unit in sample_input.units
                    }
                    placement = DiscretePlacement(
                        (
                            cell_lookup_t0[coords_by_name["a_vanguard"]],
                            cell_lookup_t0[coords_by_name["a_marksman"]],
                        ),
                        (
                            cell_lookup_t1[coords_by_name["b_vanguard"]],
                            cell_lookup_t1[coords_by_name["b_marksman"]],
                        ),
                    )
                    agg = aggregate_candidate_objectives(group, focal_team_id=0)
                    inst_rows.append(
                        {
                            "partition": partition,
                            "terrain_family": family,
                            "terrain_seed": terrain_seed,
                            "candidate_index": scenario_to_order[placement.key()],
                            "scenario_id": scenario_id,
                            "a_vanguard_cell": placement.team0_indices[0],
                            "a_marksman_cell": placement.team0_indices[1],
                            "b_vanguard_cell": placement.team1_indices[0],
                            "b_marksman_cell": placement.team1_indices[1],
                            "n_seeds": len(group),
                            **agg,
                        }
                    )

                inst_df = (
                    pd.DataFrame(inst_rows)
                    .sort_values("candidate_index")
                    .reset_index(drop=True)
                )
                inst_df.to_parquet(meta_path, index=False)
                summary_rows.extend(inst_df.to_dict(orient="records"))
                total_trials += len(frame)
                print(
                    f"[done] {partition}/{family}_s{terrain_seed}: "
                    f"{len(frame)} trials ({n_candidates} candidates) "
                    f"in {time.perf_counter() - t0:.2f}s"
                )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = output_dir / "candidate_summary.parquet"
    summary_df.to_parquet(summary_path, index=False)
    index_path = output_dir / "dataset_index.json"
    index_path.write_text(
        json.dumps(
            {
                "phase": "phase2_offline_surrogate",
                "rules_version": cfg.rules_version,
                "dataset_schema_version": cfg.dataset_schema_version,
                "objectives": list(cfg.objectives),
                "combat_seeds": list(combat_seeds),
                "total_candidates": len(summary_df),
                "total_trials": total_trials,
                "elapsed_seconds": round(time.perf_counter() - t_start, 2),
                "summary_file": summary_path.name,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"\nPhase 2a complete: {len(summary_df)} candidates / {total_trials} trials "
        f"in {time.perf_counter() - t_start:.2f}s -> {summary_path}"
    )
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 2 offline dataset.")
    parser.add_argument(
        "--config",
        type=Path,
        default=_ROOT / "experiments" / "surrogate_v1" / "frozen_config.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_ROOT / "artifacts" / "surrogate_v1" / "offline_surrogate_v1",
    )
    parser.add_argument("--train-candidates", type=int, default=1600)
    parser.add_argument("--eval-candidates", type=int, default=400)
    parser.add_argument("--instances-per-family", type=int, default=2)
    parser.add_argument("--combat-seeds", type=int, default=8)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    generate_offline_dataset(
        config_path=args.config,
        output_dir=args.output_dir,
        train_candidates=args.train_candidates,
        eval_candidates=args.eval_candidates,
        instances_per_family=args.instances_per_family,
        combat_seeds_count=args.combat_seeds,
        max_workers=args.max_workers,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
