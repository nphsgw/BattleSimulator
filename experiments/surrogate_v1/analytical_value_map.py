"""Analytical K=8 spatial value map and raw terrain encoder (§3, §8.1 model #6)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from experiments.surrogate_v1.terrains import TerrainInstance

VALUE_MAP_CHANNEL_NAMES: tuple[str, ...] = (
    "mobility_pos_x",
    "mobility_neg_x",
    "mobility_pos_y",
    "mobility_neg_y",
    "visibility_los",
    "elevation_advantage",
    "cover_value",
    "objective_reachability",
)


def _grid_coordinates(
    terrain: TerrainInstance,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    x0, x1, y0, y1 = terrain.spec.bounds.as_tuple()
    nx, ny = terrain.height_map.shape
    xs = np.linspace(x0, x1, nx, dtype=np.float64)
    ys = np.linspace(y0, y1, ny, dtype=np.float64)
    return np.meshgrid(xs, ys, indexing="ij")


def encode_raw_terrain(terrain: TerrainInstance) -> NDArray[np.float32]:
    """Encode raw terrain t as 3-channel tensor (height, cover_reduction, objective_mask)."""
    X, Y = _grid_coordinates(terrain)
    Z = np.asarray(terrain.height_map, dtype=np.float32)

    cover_map = np.zeros_like(Z, dtype=np.float32)
    for cover in terrain.covers:
        inside = np.hypot(X - cover.x, Y - cover.y) <= cover.radius
        reduction = float(1.0 - cover.hit_multiplier)
        cover_map = np.where(inside, np.maximum(cover_map, reduction), cover_map)

    obj_map = np.zeros_like(Z, dtype=np.float32)
    for obj in terrain.objectives:
        inside = np.hypot(X - obj.x, Y - obj.y) <= obj.radius
        obj_map = np.where(inside, 1.0, obj_map)

    return np.stack([Z, cover_map, obj_map], axis=0).astype(np.float32)


def _anisotropic_mobility_channels(
    height_map: NDArray[np.float64],
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
]:
    """4-direction mobility ease matching rules version 1.1: 1 / (1 + max(rise, 0))."""
    z = np.asarray(height_map, dtype=np.float64)
    nx, ny = z.shape

    rise_pos_x = np.zeros((nx, ny), dtype=np.float64)
    rise_pos_x[:-1, :] = np.maximum(z[1:, :] - z[:-1, :], 0.0)

    rise_neg_x = np.zeros((nx, ny), dtype=np.float64)
    rise_neg_x[1:, :] = np.maximum(z[:-1, :] - z[1:, :], 0.0)

    rise_pos_y = np.zeros((nx, ny), dtype=np.float64)
    rise_pos_y[:, :-1] = np.maximum(z[:, 1:] - z[:, :-1], 0.0)

    rise_neg_y = np.zeros((nx, ny), dtype=np.float64)
    rise_neg_y[:, 1:] = np.maximum(z[:, :-1] - z[:, 1:], 0.0)

    return (
        (1.0 / (1.0 + rise_pos_x)).astype(np.float32),
        (1.0 / (1.0 + rise_neg_x)).astype(np.float32),
        (1.0 / (1.0 + rise_pos_y)).astype(np.float32),
        (1.0 / (1.0 + rise_neg_y)).astype(np.float32),
    )


def _visibility_channel(
    height_map: NDArray[np.float64],
    *,
    anchor_grid: int = 6,
    ray_samples: int = 12,
) -> NDArray[np.float32]:
    """Fraction of anchor points visible from each cell under rules v1.1 LOS (+0.05)."""
    z = np.asarray(height_map, dtype=np.float64)
    nx, ny = z.shape
    ax = np.linspace(2, nx - 3, anchor_grid, dtype=np.int64)
    ay = np.linspace(2, ny - 3, anchor_grid, dtype=np.int64)
    anchors = np.array([(i, j) for i in ax for j in ay], dtype=np.float64)  # (A, 2)
    anchor_z = z[anchors[:, 0].astype(np.int64), anchors[:, 1].astype(np.int64)] + 0.05

    gx, gy = np.meshgrid(
        np.arange(nx, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        indexing="ij",
    )
    # Vectorized over all cells (N = nx*ny) and anchors (A)
    cells_x = gx.ravel()[:, None]  # (N, 1)
    cells_y = gy.ravel()[:, None]
    start_z = z.ravel()[:, None] + 0.05  # (N, 1)

    visible = np.ones((nx * ny, anchors.shape[0]), dtype=bool)
    fractions = np.linspace(0.0, 1.0, ray_samples, dtype=np.float64)[1:-1]
    for frac in fractions:
        px = np.clip(
            np.rint(cells_x + (anchors[None, :, 0] - cells_x) * frac).astype(np.int64),
            0,
            nx - 1,
        )
        py = np.clip(
            np.rint(cells_y + (anchors[None, :, 1] - cells_y) * frac).astype(np.int64),
            0,
            ny - 1,
        )
        sight_z = start_z + (anchor_z[None, :] - start_z) * frac
        visible &= z[px, py] <= sight_z

    return visible.mean(axis=1).reshape(nx, ny).astype(np.float32)


def compute_analytical_value_map(terrain: TerrainInstance) -> NDArray[np.float32]:
    """Compute placement-independent analytical K=8 value map V(t) in [0, 1].

    Channels (K=8, matching FrozenExperimentConfig.primary.bottleneck_channels_k):
      0..3: anisotropic mobility ease (+x, -x, +y, -y)
      4:    LOS visibility fraction
      5:    elevation advantage sigmoid((Z - mean) / std)
      6:    cover hit-reduction value
      7:    objective reachability / occupation value
    """
    X, Y = _grid_coordinates(terrain)
    z = np.asarray(terrain.height_map, dtype=np.float64)
    mob_px, mob_nx, mob_py, mob_ny = _anisotropic_mobility_channels(z)
    vis = _visibility_channel(z)

    z_mean = float(np.mean(z))
    z_std = max(float(np.std(z)), 0.1)
    elev = (1.0 / (1.0 + np.exp(-(z - z_mean) / z_std))).astype(np.float32)

    cover_ch = np.zeros(z.shape, dtype=np.float32)
    for cover in terrain.covers:
        dist = np.hypot(X - cover.x, Y - cover.y)
        val = np.where(
            dist <= cover.radius,
            1.0 - cover.hit_multiplier,
            (1.0 - cover.hit_multiplier)
            * np.exp(-(((dist - cover.radius) / 0.8) ** 2)),
        )
        cover_ch = np.maximum(cover_ch, val.astype(np.float32))

    obj_ch = np.zeros(z.shape, dtype=np.float32)
    for obj in terrain.objectives:
        dist = np.hypot(X - obj.x, Y - obj.y)
        val = np.where(
            dist <= obj.radius,
            1.0,
            np.exp(-((dist - obj.radius) / (2.0 * obj.radius))),
        )
        obj_ch = np.maximum(obj_ch, val.astype(np.float32))

    vmap = np.stack(
        [mob_px, mob_nx, mob_py, mob_ny, vis, elev, cover_ch, obj_ch], axis=0
    ).astype(np.float32)
    return np.clip(vmap, 0.0, 1.0)
