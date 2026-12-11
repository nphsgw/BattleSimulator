"""Phase 2 offline dataset generation for surrogate v2 (multi-instance train + eval)."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from battlesim.contracts import DATASET_SCHEMA_VERSION, RULES_VERSION
from experiments.surrogate_v1.seeds import default_seed_plan
from experiments.surrogate_v1.terrains import TerrainFamily, generate_terrain_instance
from experiments.surrogate_v2.config import FrozenExperimentConfigV2
from experiments.surrogate_v2.metrics import aggregate_candidate_objectives_v2
from experiments.surrogate_v2.placement_grid import (
    default_placement_grid_v2,
    sample_feasible_team0_placements,
    select_dual_enemy_formations,
)
from experiments.surrogate_v2.runner import (
    EvaluationTaskV2,
    run_parallel_v2_evaluations,
)

# Train families use 4 distinct terrain instances (x400 = 1,600 candidates/family)
# to give value-map encoders rich multi-terrain signal (v1 report §8).
DEFAULT_SPLIT_SPEC: tuple[tuple[str, TerrainFamily, tuple[int, ...], int], ...] = (
    ("train", "hills_cover", (0, 1, 2, 3), 400),
    ("train", "ridge_flank", (0, 1, 2, 3), 400),
    ("validation", "asymmetric_highground", (0,), 800),
    ("test", "valley_scattered_cover", (0,), 800),
    ("ood", "chokepoint_ood", (0,), 800),
    ("ood", "terraced_fortress_ood", (0,), 800),
)


def generate_offline_dataset_v2(
    *,
    frozen_path: Path = Path("experiments/surrogate_v2/frozen_config.json"),
    output_dir: Path = Path("artifacts/surrogate_v2/phase2_offline_v2"),
    seeds_per_formation: int = 6,
    max_workers: int = 8,
) -> Path:
    t0 = time.perf_counter()
    frozen = FrozenExperimentConfigV2.load(frozen_path)
    grid = default_placement_grid_v2(frozen.bounds)
    seed_plan = default_seed_plan(num_runs=frozen.primary.runs_per_condition)
    train_seeds = seed_plan.train_combat_seeds[:seeds_per_formation]

    rows: list[dict[str, object]] = []
    total_trials = 0

    for split, family, instance_seeds, count_per_instance in DEFAULT_SPLIT_SPEC:
        for inst_seed in instance_seeds:
            rng_seed = int.from_bytes(
                hashlib.sha256(
                    f"v2_offline:{split}:{family}:{inst_seed}".encode()
                ).digest()[:8],
                "little",
            )
            rng = np.random.default_rng(rng_seed)
            placements = sample_feasible_team0_placements(grid, count_per_instance, rng)
            terrain = generate_terrain_instance(family, inst_seed, bounds=frozen.bounds)
            north_t1, south_t1 = select_dual_enemy_formations(terrain, grid)

            tasks_n = [
                EvaluationTaskV2(
                    family,
                    inst_seed,
                    p,
                    s,
                    enemy_formation="north",
                    max_ticks=frozen.max_ticks,
                    stalemate_ticks=frozen.stalemate_ticks,
                )
                for p in placements
                for s in train_seeds
            ]
            tasks_s = [
                EvaluationTaskV2(
                    family,
                    inst_seed,
                    p,
                    s,
                    enemy_formation="south",
                    max_ticks=frozen.max_ticks,
                    stalemate_ticks=frozen.stalemate_ticks,
                )
                for p in placements
                for s in train_seeds
            ]
            res_n = run_parallel_v2_evaluations(tasks_n, max_workers=max_workers)
            res_s = run_parallel_v2_evaluations(tasks_s, max_workers=max_workers)
            total_trials += len(tasks_n) + len(tasks_s)

            for i, p in enumerate(placements):
                agg_n = aggregate_candidate_objectives_v2(
                    res_n[i * seeds_per_formation : (i + 1) * seeds_per_formation],
                    max_ticks=frozen.max_ticks,
                )
                agg_s = aggregate_candidate_objectives_v2(
                    res_s[i * seeds_per_formation : (i + 1) * seeds_per_formation],
                    max_ticks=frozen.max_ticks,
                )
                rows.append(
                    {
                        "split": split,
                        "terrain_family": family,
                        "terrain_seed": inst_seed,
                        "height_sha256": terrain.height_sha256,
                        "a_vanguard_cell": p.indices[0],
                        "a_marksman_cell": p.indices[1],
                        "a_flanker_cell": p.indices[2],
                        "north_enemy_cells": json.dumps(list(north_t1)),
                        "south_enemy_cells": json.dumps(list(south_t1)),
                        "net_durability_margin_vs_north": agg_n[
                            "net_durability_margin"
                        ],
                        "net_durability_margin_vs_south": agg_s[
                            "net_durability_margin"
                        ],
                        "win_rate_vs_north": agg_n["win_rate"],
                        "win_rate_vs_south": agg_s["win_rate"],
                        "undecided_rate": 0.5
                        * (agg_n["undecided_rate"] + agg_s["undecided_rate"]),
                        "stalemate_rate": 0.5
                        * (agg_n["stalemate_rate"] + agg_s["stalemate_rate"]),
                    }
                )
            print(
                f"  [{split:10s}] {family:24s} seed={inst_seed}: "
                f"{count_per_instance} candidates ({len(tasks_n) + len(tasks_s)} trials)"
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    table_path = output_dir / "candidates.parquet"
    df.to_parquet(table_path, index=False)

    elapsed = time.perf_counter() - t0
    manifest = {
        "rules_version": RULES_VERSION,
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
        "frozen_config": str(frozen_path),
        "candidates_total": len(rows),
        "trials_total": total_trials,
        "seeds_per_formation": seeds_per_formation,
        "train_combat_seeds": list(train_seeds),
        "elapsed_seconds": elapsed,
        "split_counts": df["split"].value_counts().to_dict(),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"Offline dataset saved: {len(rows)} candidates / {total_trials} trials "
        f"in {elapsed:.1f}s -> {table_path}"
    )
    return table_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate surrogate v2 offline dataset."
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds-per-formation", type=int, default=6)
    args = parser.parse_args()
    generate_offline_dataset_v2(
        seeds_per_formation=args.seeds_per_formation, max_workers=args.workers
    )


if __name__ == "__main__":
    main()
