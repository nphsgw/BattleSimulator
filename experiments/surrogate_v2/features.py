"""Feature extraction and spatial tensor builders for surrogate v2 (#4-#9)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from experiments.surrogate_v1.analytical_value_map import (
    compute_analytical_value_map,
    encode_raw_terrain,
)
from experiments.surrogate_v1.terrains import TerrainInstance
from experiments.surrogate_v2.placement_grid import (
    PlacementGridV2,
    Team0Placement,
    _sample_height,
    select_dual_enemy_formations,
)


def placement_v2_to_dual_grid_tensor(
    placement: Team0Placement,
    north_t1: tuple[int, int, int],
    south_t1: tuple[int, int, int],
    grid: PlacementGridV2,
    shape: tuple[int, int],
) -> NDArray[np.float32]:
    """Encode Team 0 (3ch) + North enemy (3ch) + South enemy (3ch) as (9, H, W)."""
    xmin, xmax, ymin, ymax = grid.bounds.as_tuple()
    tensor = np.zeros((9, shape[0], shape[1]), dtype=np.float32)
    coords = (
        grid.team0_cells[placement.indices[0]],
        grid.team0_cells[placement.indices[1]],
        grid.team0_cells[placement.indices[2]],
        grid.team1_cells[north_t1[0]],
        grid.team1_cells[north_t1[1]],
        grid.team1_cells[north_t1[2]],
        grid.team1_cells[south_t1[0]],
        grid.team1_cells[south_t1[1]],
        grid.team1_cells[south_t1[2]],
    )
    for ch, (x, y) in enumerate(coords):
        xi = int(
            np.clip(np.interp(x, (xmin, xmax), (0, shape[0] - 1)), 0, shape[0] - 1)
        )
        yi = int(
            np.clip(np.interp(y, (ymin, ymax), (0, shape[1] - 1)), 0, shape[1] - 1)
        )
        tensor[ch, xi, yi] = 1.0
    return tensor


def extract_aggregate_features_v2(
    terrain: TerrainInstance,
    placement: Team0Placement,
    north_t1: tuple[int, int, int],
    south_t1: tuple[int, int, int],
    grid: PlacementGridV2,
) -> NDArray[np.float32]:
    """Fixed-length 36-D non-spatial feature vector for baseline model #4 (aggregate_mlp)."""
    z = terrain.height_map
    z_mean = float(np.mean(z))
    z_std = float(np.std(z))
    z_max = float(np.max(z))
    cover_count = float(len(terrain.covers))
    cover_area = float(sum(math.pi * c.radius * c.radius for c in terrain.covers))
    obj_count = float(len(terrain.objectives))

    a = tuple(grid.team0_cells[i] for i in placement.indices)
    bn = tuple(grid.team1_cells[i] for i in north_t1)
    bs = tuple(grid.team1_cells[i] for i in south_t1)

    d_a01 = math.hypot(a[0][0] - a[1][0], a[0][1] - a[1][1])
    d_a02 = math.hypot(a[0][0] - a[2][0], a[0][1] - a[2][1])
    d_a12 = math.hypot(a[1][0] - a[2][0], a[1][1] - a[2][1])

    ax = (a[0][0] + a[1][0] + a[2][0]) / 3.0
    ay = (a[0][1] + a[1][1] + a[2][1]) / 3.0
    bnx = (bn[0][0] + bn[1][0] + bn[2][0]) / 3.0
    bny = (bn[0][1] + bn[1][1] + bn[2][1]) / 3.0
    bsx = (bs[0][0] + bs[1][0] + bs[2][0]) / 3.0
    bsy = (bs[0][1] + bs[1][1] + bs[2][1]) / 3.0

    d_an = tuple(math.hypot(pt[0] - bnx, pt[1] - bny) for pt in a)
    d_as = tuple(math.hypot(pt[0] - bsx, pt[1] - bsy) for pt in a)
    a_mean_z = float(np.mean([_sample_height(terrain, pt[0], pt[1]) for pt in a]))

    return np.array(
        [
            z_mean,
            z_std,
            z_max,
            cover_count,
            cover_area,
            obj_count,
            a[0][0],
            a[0][1],
            a[1][0],
            a[1][1],
            a[2][0],
            a[2][1],
            bn[0][0],
            bn[0][1],
            bn[1][0],
            bn[1][1],
            bn[2][0],
            bn[2][1],
            bs[0][0],
            bs[0][1],
            bs[1][0],
            bs[1][1],
            bs[2][0],
            bs[2][1],
            d_a01,
            d_a02,
            d_a12,
            ax,
            ay,
            d_an[0],
            d_an[1],
            d_an[2],
            d_as[0],
            d_as[1],
            d_as[2],
            a_mean_z,
        ],
        dtype=np.float32,
    )


def build_batch_tensors_v2(
    terrain: TerrainInstance,
    placements: list[Team0Placement],
    grid: PlacementGridV2,
    *,
    north_t1: tuple[int, int, int] | None = None,
    south_t1: tuple[int, int, int] | None = None,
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
    if north_t1 is None or south_t1 is None:
        north_t1, south_t1 = select_dual_enemy_formations(terrain, grid)
    n = len(placements)
    shape = (raw.shape[1], raw.shape[2])
    raw_batch = np.broadcast_to(raw[None, ...], (n, *raw.shape)).copy()
    ana_batch = np.broadcast_to(ana[None, ...], (n, *ana.shape)).copy()
    pl_batch = np.stack(
        [
            placement_v2_to_dual_grid_tensor(p, north_t1, south_t1, grid, shape)
            for p in placements
        ],
        axis=0,
    )
    agg_batch = np.stack(
        [
            extract_aggregate_features_v2(terrain, p, north_t1, south_t1, grid)
            for p in placements
        ],
        axis=0,
    )
    return raw_batch, pl_batch, ana_batch, agg_batch
