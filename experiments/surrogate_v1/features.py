"""Shared feature extraction and tensor builders for surrogate models (#4-#9)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from experiments.surrogate_v1.analytical_value_map import (
    compute_analytical_value_map,
    encode_raw_terrain,
)
from experiments.surrogate_v1.placement_grid import (
    DiscretePlacement,
    PlacementGrid,
    placement_to_grid_tensor,
)
from experiments.surrogate_v1.terrains import TerrainInstance


def extract_aggregate_features(
    terrain: TerrainInstance,
    placement: DiscretePlacement,
    grid: PlacementGrid,
) -> NDArray[np.float32]:
    """Fixed-length non-spatial feature vector for baseline model #4 (aggregate_mlp)."""
    z = terrain.height_map
    z_mean = float(np.mean(z))
    z_std = float(np.std(z))
    z_max = float(np.max(z))
    cover_count = float(len(terrain.covers))
    cover_area = float(sum(math.pi * c.radius * c.radius for c in terrain.covers))
    obj_count = float(len(terrain.objectives))

    c_a0 = grid.team0_cells[placement.team0_indices[0]]
    c_a1 = grid.team0_cells[placement.team0_indices[1]]
    c_b0 = grid.team1_cells[placement.team1_indices[0]]
    c_b1 = grid.team1_cells[placement.team1_indices[1]]

    # Pairwise distances between friendly units and across opposing units
    d_a0_a1 = math.hypot(c_a0[0] - c_a1[0], c_a0[1] - c_a1[1])
    d_b0_b1 = math.hypot(c_b0[0] - c_b1[0], c_b0[1] - c_b1[1])
    d_a0_b0 = math.hypot(c_a0[0] - c_b0[0], c_a0[1] - c_b0[1])
    d_a0_b1 = math.hypot(c_a0[0] - c_b1[0], c_a0[1] - c_b1[1])
    d_a1_b0 = math.hypot(c_a1[0] - c_b0[0], c_a1[1] - c_b0[1])
    d_a1_b1 = math.hypot(c_a1[0] - c_b1[0], c_a1[1] - c_b1[1])

    # Centroids
    ax = 0.5 * (c_a0[0] + c_a1[0])
    ay = 0.5 * (c_a0[1] + c_a1[1])
    bx = 0.5 * (c_b0[0] + c_b1[0])
    by = 0.5 * (c_b0[1] + c_b1[1])

    return np.array(
        [
            z_mean,
            z_std,
            z_max,
            cover_count,
            cover_area,
            obj_count,
            c_a0[0],
            c_a0[1],
            c_a1[0],
            c_a1[1],
            c_b0[0],
            c_b0[1],
            c_b1[0],
            c_b1[1],
            d_a0_a1,
            d_b0_b1,
            d_a0_b0,
            d_a0_b1,
            d_a1_b0,
            d_a1_b1,
            ax,
            ay,
            bx,
            by,
        ],
        dtype=np.float32,
    )


def build_batch_tensors(
    terrain: TerrainInstance,
    placements: list[DiscretePlacement],
    grid: PlacementGrid,
    *,
    cached_raw: NDArray[np.float32] | None = None,
    cached_analytical: NDArray[np.float32] | None = None,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
]:
    """Build (raw_terrain, placement_grid, analytical_vmap, agg_features) for one terrain."""
    raw = encode_raw_terrain(terrain) if cached_raw is None else cached_raw
    ana = (
        compute_analytical_value_map(terrain)
        if cached_analytical is None
        else cached_analytical
    )
    n = len(placements)
    shape = (raw.shape[1], raw.shape[2])
    raw_batch = np.broadcast_to(raw[None, ...], (n, *raw.shape)).copy()
    ana_batch = np.broadcast_to(ana[None, ...], (n, *ana.shape)).copy()
    pl_batch = np.stack(
        [placement_to_grid_tensor(p, grid, shape) for p in placements], axis=0
    )
    agg_batch = np.stack(
        [extract_aggregate_features(terrain, p, grid) for p in placements], axis=0
    )
    return raw_batch, pl_batch, ana_batch, agg_batch
