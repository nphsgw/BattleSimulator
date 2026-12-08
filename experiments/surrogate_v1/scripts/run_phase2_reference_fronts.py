"""Phase 2b: Approximate reference Pareto fronts using hold-out combat seeds (§9.3, §11)."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import cast

import numpy as np

import battlesim as bsm
from battlesim.contracts import BattleResult
from experiments.surrogate_v1.config import FrozenExperimentConfig
from experiments.surrogate_v1.metrics import (
    aggregate_candidate_objectives,
    hypervolume_2d,
    pareto_front_indices,
)
from experiments.surrogate_v1.nsga2 import (
    fast_non_dominated_sort,
    generate_offspring,
    nsga2_select,
)
from experiments.surrogate_v1.placement_grid import (
    DiscretePlacement,
    PlacementGrid,
    default_placement_grid,
    sample_feasible_placements,
)
from experiments.surrogate_v1.runner import EvaluationTask, run_parallel_evaluations
from experiments.surrogate_v1.seeds import default_seed_plan
from experiments.surrogate_v1.terrains import TerrainFamily

_ROOT = Path(__file__).resolve().parents[3]


def _eval_candidates_batch(
    family: TerrainFamily,
    terrain_seed: int,
    placements: list[DiscretePlacement],
    combat_seeds: tuple[int, ...],
    *,
    cfg: FrozenExperimentConfig,
    grid: PlacementGrid,
    max_workers: int,
    output_path: Path | None = None,
) -> tuple[dict[tuple[int, int, int, int], dict[str, float]], tuple[BattleResult, ...]]:
    tasks = [
        EvaluationTask(
            terrain_family=family,
            terrain_seed=terrain_seed,
            placement=placement,
            combat_seed=s,
            scenario_family=f"ref_front_{family}",
            max_ticks=cfg.max_ticks,
            stalemate_ticks=cfg.stalemate_ticks,
        )
        for placement in placements
        for s in combat_seeds
    ]
    _, results = run_parallel_evaluations(
        tasks,
        output=output_path,
        max_workers=max_workers,
        chunk_size=64,
        manifest_extra={
            "phase": "phase2_reference_front",
            "terrain_family": family,
            "terrain_seed": terrain_seed,
            "holdout_combat_seeds": list(combat_seeds),
        },
    )
    if output_path is not None:
        export_issues = bsm.validate_export(output_path)
        result_issues = bsm.validate_results(results)
        if export_issues or result_issues:
            raise RuntimeError(
                f"Reference front export validation failed for {output_path}: "
                f"export={export_issues}, results={result_issues}"
            )

    cell_lookup_t0 = {
        (round(x, 4), round(y, 4)): idx for idx, (x, y) in enumerate(grid.team0_cells)
    }
    cell_lookup_t1 = {
        (round(x, 4), round(y, 4)): idx for idx, (x, y) in enumerate(grid.team1_cells)
    }
    by_key: dict[tuple[int, int, int, int], list[BattleResult]] = defaultdict(list)
    for res in results:
        assert res.trial_input is not None
        coords = {
            unit.unit: (round(unit.x, 4), round(unit.y, 4))
            for unit in res.trial_input.units
        }
        key = (
            cell_lookup_t0[coords["a_vanguard"]],
            cell_lookup_t0[coords["a_marksman"]],
            cell_lookup_t1[coords["b_vanguard"]],
            cell_lookup_t1[coords["b_marksman"]],
        )
        by_key[key].append(res)

    metrics_by_key = {
        key: aggregate_candidate_objectives(group, focal_team_id=0)
        for key, group in by_key.items()
    }
    return metrics_by_key, results


def approximate_reference_fronts(
    *,
    config_path: Path,
    output_dir: Path,
    initial_samples: int = 300,
    nsga_generations: int = 12,
    population_size: int = 60,
    stage_a_seeds: int = 4,
    reeval_top_k: int = 80,
    max_workers: int = 8,
    resume: bool = True,
) -> Path:
    """Approximate reference Pareto fronts on 6 evaluation terrains using hold-out seeds."""
    t_start = time.perf_counter()
    cfg = FrozenExperimentConfig.load(config_path)
    grid = default_placement_grid(cfg.bounds)
    seed_plan = default_seed_plan(num_runs=cfg.primary.runs_per_condition)
    holdout_all = seed_plan.holdout_combat_seeds
    holdout_stage_a = holdout_all[:stage_a_seeds]
    obj1, obj2 = cfg.objectives

    output_dir.mkdir(parents=True, exist_ok=True)
    target_families: tuple[TerrainFamily, ...] = tuple(
        cast(TerrainFamily, fam)
        for fam in (*cfg.terrain_families_confirmatory, *cfg.terrain_families_ood)
    )
    summary: dict[str, object] = {}

    for family in target_families:
        terrain_seed = 0
        front_json = output_dir / f"{family}_s{terrain_seed}.json"
        reeval_parquet = output_dir / f"{family}_s{terrain_seed}_holdout64.parquet"

        if resume and front_json.exists() and reeval_parquet.exists():
            if not bsm.validate_export(reeval_parquet):
                loaded = json.loads(front_json.read_text(encoding="utf-8"))
                summary[f"{family}_s{terrain_seed}"] = loaded
                print(
                    f"[skip/resume] {family}_s{terrain_seed}: "
                    f"HV={loaded['hypervolume']:.3f}, nd={loaded['non_dominated_count']}"
                )
                continue

        t0 = time.perf_counter()
        rng = np.random.default_rng(
            int.from_bytes(
                hashlib.sha256(f"ref_front:{family}:{terrain_seed}".encode()).digest()[
                    :8
                ],
                "little",
            )
        )
        # Stage A: High-density random + NSGA-II search on hold-out subset (zero leakage).
        archive_placements: list[DiscretePlacement] = sample_feasible_placements(
            grid, initial_samples, rng, unique=True
        )
        seen_keys = {p.key() for p in archive_placements}
        stage_a_metrics, _ = _eval_candidates_batch(
            family,
            terrain_seed,
            archive_placements,
            holdout_stage_a,
            cfg=cfg,
            grid=grid,
            max_workers=max_workers,
        )
        archive_objs = np.array(
            [
                [stage_a_metrics[p.key()][obj1], stage_a_metrics[p.key()][obj2]]
                for p in archive_placements
            ],
            dtype=np.float64,
        )
        pop_idx = nsga2_select(archive_objs, population_size)
        pop_placements = [archive_placements[i] for i in pop_idx]
        pop_objs = archive_objs[pop_idx]

        for _ in range(nsga_generations):
            offspring = generate_offspring(
                pop_placements,
                pop_objs,
                population_size,
                grid,
                rng,
                seen_keys=seen_keys,
                mutation_rate=0.25,
            )
            if not offspring:
                break
            seen_keys.update(p.key() for p in offspring)
            off_metrics, _ = _eval_candidates_batch(
                family,
                terrain_seed,
                offspring,
                holdout_stage_a,
                cfg=cfg,
                grid=grid,
                max_workers=max_workers,
            )
            off_objs = np.array(
                [
                    [off_metrics[p.key()][obj1], off_metrics[p.key()][obj2]]
                    for p in offspring
                ],
                dtype=np.float64,
            )
            archive_placements.extend(offspring)
            archive_objs = np.vstack([archive_objs, off_objs])
            combined_p = pop_placements + offspring
            combined_o = np.vstack([pop_objs, off_objs])
            next_idx = nsga2_select(combined_o, population_size)
            pop_placements = [combined_p[i] for i in next_idx]
            pop_objs = combined_o[next_idx]

        # Collect top non-dominated ranks (up to reeval_top_k) for full 64-seed hold-out eval.
        fronts = fast_non_dominated_sort(archive_objs)
        top_indices: list[int] = []
        for f in fronts:
            for idx in f:
                top_indices.append(idx)
                if len(top_indices) >= reeval_top_k:
                    break
            if len(top_indices) >= reeval_top_k:
                break
        top_placements = [archive_placements[i] for i in top_indices]

        # Stage B: Exact 64-seed hold-out re-evaluation (§9.3).
        holdout_metrics, _ = _eval_candidates_batch(
            family,
            terrain_seed,
            top_placements,
            holdout_all,
            cfg=cfg,
            grid=grid,
            max_workers=max_workers,
            output_path=reeval_parquet,
        )
        reeval_objs = np.array(
            [
                [holdout_metrics[p.key()][obj1], holdout_metrics[p.key()][obj2]]
                for p in top_placements
            ],
            dtype=np.float64,
        )
        nd_idx = pareto_front_indices(reeval_objs)
        nd_points = reeval_objs[nd_idx]
        order = np.argsort(-nd_points[:, 0])
        nd_idx = nd_idx[order]
        nd_points = nd_points[order]
        hv = hypervolume_2d(nd_points, cfg.hypervolume_reference_point)

        record = {
            "terrain_family": family,
            "terrain_seed": terrain_seed,
            "objectives": [obj1, obj2],
            "holdout_seed_count": len(holdout_all),
            "stage_a_candidates": len(archive_placements),
            "stage_a_seeds": len(holdout_stage_a),
            "stage_b_reevaluated": len(top_placements),
            "non_dominated_count": int(len(nd_idx)),
            "hypervolume": float(hv),
            "reference_point": list(cfg.hypervolume_reference_point),
            "front_points": [[float(pt[0]), float(pt[1])] for pt in nd_points],
            "front_placements": [list(top_placements[int(i)].key()) for i in nd_idx],
            "holdout_parquet": reeval_parquet.name,
        }
        front_json.write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        summary[f"{family}_s{terrain_seed}"] = record
        print(
            f"[done] {family}_s{terrain_seed}: stageA={len(archive_placements)} cands, "
            f"stageB={len(top_placements)}x{len(holdout_all)} seeds, "
            f"nd={len(nd_idx)}, HV={hv:.2f} in {time.perf_counter() - t0:.2f}s"
        )

    index_path = output_dir / "reference_fronts_index.json"
    index_path.write_text(
        json.dumps(
            {
                "phase": "phase2_reference_fronts",
                "rules_version": cfg.rules_version,
                "dataset_schema_version": cfg.dataset_schema_version,
                "holdout_combat_seeds": list(holdout_all),
                "elapsed_seconds": round(time.perf_counter() - t_start, 2),
                "terrains": summary,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"\nPhase 2b complete in {time.perf_counter() - t_start:.2f}s -> {index_path}"
    )
    return index_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Approximate Phase 2 reference Pareto fronts."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_ROOT / "experiments" / "surrogate_v1" / "frozen_config.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_ROOT / "artifacts" / "surrogate_v1" / "reference_fronts_v1",
    )
    parser.add_argument("--initial-samples", type=int, default=300)
    parser.add_argument("--nsga-generations", type=int, default=12)
    parser.add_argument("--population-size", type=int, default=60)
    parser.add_argument("--stage-a-seeds", type=int, default=4)
    parser.add_argument("--reeval-top-k", type=int, default=80)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    approximate_reference_fronts(
        config_path=args.config,
        output_dir=args.output_dir,
        initial_samples=args.initial_samples,
        nsga_generations=args.nsga_generations,
        population_size=args.population_size,
        stage_a_seeds=args.stage_a_seeds,
        reeval_top_k=args.reeval_top_k,
        max_workers=args.max_workers,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
