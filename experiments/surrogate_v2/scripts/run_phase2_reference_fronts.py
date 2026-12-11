"""Phase 2 approximate reference Pareto fronts for surrogate v2 (64 hold-out seeds)."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from battlesim.contracts import RULES_VERSION
from experiments.surrogate_v1.seeds import default_seed_plan
from experiments.surrogate_v1.terrains import TerrainFamily, generate_terrain_instance
from experiments.surrogate_v2.config import FrozenExperimentConfigV2
from experiments.surrogate_v2.metrics import (
    aggregate_candidate_objectives_v2,
    hypervolume_2d,
    pareto_front_indices,
)
from experiments.surrogate_v2.nsga2 import generate_offspring_v2, nsga2_select
from experiments.surrogate_v2.placement_grid import (
    Team0Placement,
    default_placement_grid_v2,
    sample_feasible_team0_placements,
    select_dual_enemy_formations,
)
from experiments.surrogate_v2.runner import (
    EvaluationTaskV2,
    run_parallel_v2_evaluations,
)


def _eval_dual_batch(
    family: TerrainFamily,
    placements: list[Team0Placement],
    seeds_north: tuple[int, ...],
    seeds_south: tuple[int, ...],
    *,
    max_ticks: int,
    stalemate_ticks: int,
    max_workers: int,
) -> np.ndarray:
    tasks_n = [
        EvaluationTaskV2(
            family,
            0,
            p,
            s,
            enemy_formation="north",
            max_ticks=max_ticks,
            stalemate_ticks=stalemate_ticks,
        )
        for p in placements
        for s in seeds_north
    ]
    tasks_s = [
        EvaluationTaskV2(
            family,
            0,
            p,
            s,
            enemy_formation="south",
            max_ticks=max_ticks,
            stalemate_ticks=stalemate_ticks,
        )
        for p in placements
        for s in seeds_south
    ]
    res_n = run_parallel_v2_evaluations(tasks_n, max_workers=max_workers)
    res_s = run_parallel_v2_evaluations(tasks_s, max_workers=max_workers)
    kn = len(seeds_north)
    ks = len(seeds_south)
    pts = np.empty((len(placements), 2), dtype=np.float64)
    for i in range(len(placements)):
        agg_n = aggregate_candidate_objectives_v2(
            res_n[i * kn : (i + 1) * kn], max_ticks=max_ticks
        )
        agg_s = aggregate_candidate_objectives_v2(
            res_s[i * ks : (i + 1) * ks], max_ticks=max_ticks
        )
        pts[i, 0] = agg_n["net_durability_margin"]
        pts[i, 1] = agg_s["net_durability_margin"]
    return pts


def compute_reference_fronts_v2(
    *,
    frozen_path: Path = Path("experiments/surrogate_v2/frozen_config.json"),
    output_dir: Path = Path("artifacts/surrogate_v2/phase2_reference_fronts_v2"),
    random_samples: int = 800,
    nsga_generations: int = 8,
    nsga_pop: int = 50,
    reeval_top_k: int = 64,
    max_workers: int = 8,
) -> Path:
    t0 = time.perf_counter()
    frozen = FrozenExperimentConfigV2.load(frozen_path)
    grid = default_placement_grid_v2(frozen.bounds)
    seed_plan = default_seed_plan(num_runs=frozen.primary.runs_per_condition)
    search_seeds = seed_plan.train_combat_seeds[:6]
    # 64 disjoint hold-out combat seeds split 32 north + 32 south.
    holdout_n = seed_plan.holdout_combat_seeds[:32]
    holdout_s = seed_plan.holdout_combat_seeds[32:64]

    all_families: tuple[TerrainFamily, ...] = (
        *frozen.terrain_families_confirmatory,  # type: ignore[misc]
        *frozen.terrain_families_ood,  # type: ignore[misc]
    )
    fronts_payload: dict[str, Any] = {}
    ref_pt = (
        float(frozen.hypervolume_reference_point[0]),
        float(frozen.hypervolume_reference_point[1]),
    )

    for family in all_families:
        tf0 = time.perf_counter()
        rng_seed = int.from_bytes(
            hashlib.sha256(f"v2_reffront:{family}".encode()).digest()[:8], "little"
        )
        rng = np.random.default_rng(rng_seed)
        terrain = generate_terrain_instance(family, 0, bounds=frozen.bounds)
        north_t1, south_t1 = select_dual_enemy_formations(terrain, grid)

        # 1. Dense random screening.
        pool = sample_feasible_team0_placements(grid, random_samples, rng)
        pool_objs = _eval_dual_batch(
            family,
            pool,
            search_seeds,
            search_seeds,
            max_ticks=frozen.max_ticks,
            stalemate_ticks=frozen.stalemate_ticks,
            max_workers=max_workers,
        )
        seen = {p.key() for p in pool}

        # 2. NSGA-II refinement starting from top nsga_pop of random screening.
        sel_idx = nsga2_select(pool_objs, nsga_pop)
        pop = [pool[i] for i in sel_idx]
        pop_objs = pool_objs[sel_idx]

        all_cands = list(pool)
        all_objs = [pool_objs]
        for _ in range(nsga_generations):
            offspring = generate_offspring_v2(pop, pop_objs, nsga_pop, grid, rng)
            novel = []
            for child in offspring:
                if child.key() not in seen:
                    seen.add(child.key())
                    novel.append(child)
            if not novel:
                continue
            novel_objs = _eval_dual_batch(
                family,
                novel,
                search_seeds,
                search_seeds,
                max_ticks=frozen.max_ticks,
                stalemate_ticks=frozen.stalemate_ticks,
                max_workers=max_workers,
            )
            all_cands.extend(novel)
            all_objs.append(novel_objs)
            combined_pop = pop + novel
            combined_objs = np.vstack((pop_objs, novel_objs))
            keep = nsga2_select(combined_objs, nsga_pop)
            pop = [combined_pop[i] for i in keep]
            pop_objs = combined_objs[keep]

        merged_objs = np.vstack(all_objs)
        top_idx = nsga2_select(merged_objs, min(reeval_top_k, len(all_cands)))
        top_cands = [all_cands[i] for i in top_idx]

        # 3. Strict hold-out re-evaluation on 64 unseen combat seeds (32N + 32S).
        holdout_objs = _eval_dual_batch(
            family,
            top_cands,
            holdout_n,
            holdout_s,
            max_ticks=frozen.max_ticks,
            stalemate_ticks=frozen.stalemate_ticks,
            max_workers=max_workers,
        )
        nd_idx = pareto_front_indices(holdout_objs)
        nd_pts = holdout_objs[nd_idx]
        nd_cands = [list(top_cands[i].indices) for i in nd_idx]
        ref_hv = hypervolume_2d(nd_pts, ref_pt)

        fronts_payload[family] = {
            "terrain_seed": 0,
            "height_sha256": terrain.height_sha256,
            "north_enemy_cells": list(north_t1),
            "south_enemy_cells": list(south_t1),
            "search_candidates_evaluated": len(all_cands),
            "holdout_reevaluated": len(top_cands),
            "reference_front_size": int(nd_pts.shape[0]),
            "reference_hypervolume": float(ref_hv),
            "reference_points": nd_pts.tolist(),
            "reference_placements": nd_cands,
            "elapsed_seconds": time.perf_counter() - tf0,
        }
        print(
            f"  {family:24s} searched={len(all_cands)} -> ND={nd_pts.shape[0]:2d} "
            f"HV={ref_hv:.4f} ({time.perf_counter() - tf0:.1f}s)"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "reference_fronts.json"
    summary = {
        "rules_version": RULES_VERSION,
        "frozen_config": str(frozen_path),
        "holdout_seeds_north": list(holdout_n),
        "holdout_seeds_south": list(holdout_s),
        "hypervolume_reference_point": list(ref_pt),
        "elapsed_seconds": time.perf_counter() - t0,
        "fronts": fronts_payload,
    }
    out_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Reference fronts saved in {summary['elapsed_seconds']:.1f}s -> {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Approximate reference Pareto fronts for surrogate v2."
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--random-samples", type=int, default=800)
    parser.add_argument("--nsga-generations", type=int, default=8)
    args = parser.parse_args()
    compute_reference_fronts_v2(
        random_samples=args.random_samples,
        nsga_generations=args.nsga_generations,
        max_workers=args.workers,
    )


if __name__ == "__main__":
    main()
