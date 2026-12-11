"""Extended training-only terrain families for v2.1 multi-terrain transfer."""

from __future__ import annotations

import hashlib
from typing import Literal, cast

import numpy as np

from battlesim.contracts import CoverZone, ObjectiveZone
from experiments.surrogate_v1.config import ExperimentBounds
from experiments.surrogate_v1.terrains import (
    TerrainFamily,
    TerrainInstance,
    TerrainSpec,
    _finalize_instance,
    _gaussian,
    _grid_coords,
    generate_terrain_instance,
)

V21TrainOnlyFamily = Literal[
    "twin_peaks_pass",
    "diagonal_escarpment",
    "central_basin_rim",
    "staggered_baffles",
]

V21TerrainFamily = TerrainFamily | V21TrainOnlyFamily

V21_TRAIN_FAMILIES: tuple[V21TerrainFamily, ...] = (
    "hills_cover",
    "ridge_flank",
    "twin_peaks_pass",
    "diagonal_escarpment",
    "central_basin_rim",
    "staggered_baffles",
)

V21_EVAL_FAMILIES: tuple[TerrainFamily, ...] = (
    "valley_scattered_cover",
    "chokepoint_ood",
    "terraced_fortress_ood",
)

_NEW_FAMILIES: frozenset[str] = frozenset(
    {
        "twin_peaks_pass",
        "diagonal_escarpment",
        "central_basin_rim",
        "staggered_baffles",
    }
)


def generate_terrain_v21(
    family: V21TerrainFamily,
    instance_seed: int,
    *,
    bounds: ExperimentBounds | None = None,
) -> TerrainInstance:
    """Generate either an existing v1/v2 family or one of the 4 new v2.1 training families."""
    sel_bounds = ExperimentBounds() if bounds is None else bounds
    if family not in _NEW_FAMILIES:
        return generate_terrain_instance(
            cast(TerrainFamily, family), instance_seed, bounds=sel_bounds
        )

    X, Y = _grid_coords(sel_bounds)
    rng = np.random.default_rng(
        int.from_bytes(
            hashlib.sha256(f"v21:{family}:{instance_seed}".encode()).digest()[:8],
            "little",
        )
    )
    Z = np.zeros_like(X, dtype=np.float64)
    covers: list[CoverZone] = []
    objectives: list[ObjectiveZone] = []

    if family == "twin_peaks_pass":
        # Two distinct peaks flanking a central pass + outer flank lanes + objective.
        y1 = float(rng.uniform(2.5, 3.6))
        y2 = float(rng.uniform(6.4, 7.5))
        xc = float(rng.uniform(4.5, 5.5))
        Z += _gaussian(X, Y, xc, y1, 1.0, 1.1, float(rng.uniform(1.1, 1.5)))
        Z += _gaussian(X, Y, xc, y2, 1.0, 1.1, float(rng.uniform(1.1, 1.5)))
        Z += _gaussian(X, Y, float(rng.uniform(2.0, 3.2)), 5.0, 1.3, 1.8, 0.45)
        Z += _gaussian(X, Y, float(rng.uniform(6.8, 8.0)), 5.0, 1.3, 1.8, 0.45)
        covers.append(
            CoverZone(
                x=3.2, y=float(rng.uniform(4.2, 5.8)), radius=0.85, hit_multiplier=0.55
            )
        )
        covers.append(
            CoverZone(
                x=6.8, y=float(rng.uniform(4.2, 5.8)), radius=0.85, hit_multiplier=0.55
            )
        )
        objectives.append(ObjectiveZone(x=xc, y=5.0, radius=1.0, capture_ticks=12))

    elif family == "diagonal_escarpment":
        # Diagonal ridge/terrace creating asymmetric high-ground lines across the map.
        sign = 1.0 if (instance_seed % 2 == 0) else -1.0
        shift = float(rng.uniform(-0.8, 0.8))
        coord = sign * (Y - 5.0) + 0.7 * (X - 5.0) + shift
        Z += 0.9 / (1.0 + np.exp(-1.1 * coord))
        Z += _gaussian(
            X,
            Y,
            float(rng.uniform(3.0, 7.0)),
            float(rng.uniform(2.5, 7.5)),
            1.4,
            1.4,
            0.4,
        )
        covers.append(
            CoverZone(
                x=float(rng.uniform(2.5, 4.0)),
                y=float(rng.uniform(2.0, 4.0)),
                radius=0.9,
                hit_multiplier=0.55,
            )
        )
        covers.append(
            CoverZone(
                x=float(rng.uniform(6.0, 7.5)),
                y=float(rng.uniform(6.0, 8.0)),
                radius=0.9,
                hit_multiplier=0.55,
            )
        )
        covers.append(CoverZone(x=5.0, y=5.0, radius=0.8, hit_multiplier=0.6))

    elif family == "central_basin_rim":
        # Elevated rim around a lower central basin with a contested central objective.
        r = np.hypot(X - 5.0, Y - 5.0)
        rim_radius = float(rng.uniform(3.2, 3.8))
        Z += 0.85 * np.exp(-0.5 * ((r - rim_radius) / 1.1) ** 2)
        Z -= 0.35 * np.exp(-0.5 * (r / 1.6) ** 2)
        Z = np.maximum(Z - float(np.min(Z)), 0.0)
        covers.append(
            CoverZone(
                x=2.8, y=float(rng.uniform(2.5, 4.0)), radius=0.85, hit_multiplier=0.55
            )
        )
        covers.append(
            CoverZone(
                x=2.8, y=float(rng.uniform(6.0, 7.5)), radius=0.85, hit_multiplier=0.55
            )
        )
        covers.append(
            CoverZone(
                x=7.2, y=float(rng.uniform(2.5, 4.0)), radius=0.85, hit_multiplier=0.55
            )
        )
        covers.append(
            CoverZone(
                x=7.2, y=float(rng.uniform(6.0, 7.5)), radius=0.85, hit_multiplier=0.55
            )
        )
        objectives.append(ObjectiveZone(x=5.0, y=5.0, radius=1.1, capture_ticks=12))

    elif family == "staggered_baffles":
        # Staggered small LOS hills + scattered cover zones encouraging flanking corridors.
        centers = (
            (3.6, float(rng.uniform(2.2, 3.2))),
            (5.0, float(rng.uniform(4.5, 5.5))),
            (6.4, float(rng.uniform(6.8, 7.8))),
            (3.8, float(rng.uniform(7.0, 8.0))),
            (6.2, float(rng.uniform(2.0, 3.0))),
        )
        for cx, cy in centers:
            Z += _gaussian(X, Y, cx, cy, 0.85, 0.85, float(rng.uniform(0.8, 1.3)))
        for cx, cy in ((2.6, 5.0), (5.0, 2.2), (5.0, 7.8), (7.4, 5.0)):
            covers.append(CoverZone(x=cx, y=cy, radius=0.8, hit_multiplier=0.55))

    spec = TerrainSpec(
        family=cast(TerrainFamily, family),
        instance_seed=instance_seed,
        bounds=sel_bounds,
    )
    return _finalize_instance(spec, Z, tuple(covers), tuple(objectives))
