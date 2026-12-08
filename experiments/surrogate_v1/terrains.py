"""Deterministic terrain family generator and H5 local interventions (§7, §11, §12.2)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from battlesim.contracts import CoverZone, ObjectiveZone
from experiments.surrogate_v1.config import ExperimentBounds

TerrainFamily = Literal[
    "hills_cover",
    "ridge_flank",
    "asymmetric_highground",
    "valley_scattered_cover",
    "chokepoint_ood",
    "terraced_fortress_ood",
    "pilot_mixed_a",
    "pilot_mixed_b",
]

TERRAIN_FAMILIES: dict[str, tuple[TerrainFamily, ...]] = {
    "train": ("hills_cover", "ridge_flank"),
    "validation": ("asymmetric_highground",),
    "test": ("valley_scattered_cover",),
    "ood": ("chokepoint_ood", "terraced_fortress_ood"),
    "pilot": ("pilot_mixed_a", "pilot_mixed_b"),
}

InterventionKind = Literal["cover", "high_ground", "rough_slope"]
INTERVENTION_KINDS: tuple[InterventionKind, ...] = (
    "cover",
    "high_ground",
    "rough_slope",
)


@dataclass(frozen=True)
class TerrainSpec:
    """Explicit generation parameters for one terrain instance."""

    family: TerrainFamily
    instance_seed: int
    intervention_id: str | None = None
    intervention_kind: InterventionKind | None = None
    bounds: ExperimentBounds = ExperimentBounds()


@dataclass(frozen=True)
class TerrainInstance:
    """Realized terrain height array and tactical zones (read-only height_map)."""

    spec: TerrainSpec
    height_map: NDArray[np.float64]
    covers: tuple[CoverZone, ...]
    objectives: tuple[ObjectiveZone, ...]
    height_sha256: str

    def metadata_dict(self) -> dict[str, object]:
        return {
            "family": self.spec.family,
            "instance_seed": self.spec.instance_seed,
            "intervention_id": self.spec.intervention_id,
            "intervention_kind": self.spec.intervention_kind,
            "height_sha256": self.height_sha256,
        }


@dataclass(frozen=True)
class InterventionSpec:
    """One local terrain intervention for H5 internal validity (§7)."""

    intervention_id: str
    kind: InterventionKind
    operation: Literal["add", "remove"]
    center_x: float
    center_y: float
    radius: float
    strength: float


def _grid_coords(
    bounds: ExperimentBounds,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    x0, x1, y0, y1 = bounds.as_tuple()
    nx = int((x1 - x0) / bounds.terrain_resolution)
    ny = int((y1 - y0) / bounds.terrain_resolution)
    xs = np.linspace(x0, x1, nx, dtype=np.float64)
    ys = np.linspace(y0, y1, ny, dtype=np.float64)
    return np.meshgrid(xs, ys, indexing="ij")


def _gaussian(
    X: NDArray[np.float64],
    Y: NDArray[np.float64],
    cx: float,
    cy: float,
    sigma_x: float,
    sigma_y: float,
    amplitude: float,
) -> NDArray[np.float64]:
    dx = (X - cx) / sigma_x
    dy = (Y - cy) / sigma_y
    return amplitude * np.exp(-0.5 * (dx * dx + dy * dy))


def _finalize_instance(
    spec: TerrainSpec,
    height_map: NDArray[np.float64],
    covers: tuple[CoverZone, ...],
    objectives: tuple[ObjectiveZone, ...],
) -> TerrainInstance:
    arr = np.ascontiguousarray(height_map, dtype=np.float64)
    if arr.ndim != 2 or not np.isfinite(arr).all():
        raise ValueError("generated height_map must be finite 2-D float64")
    arr.setflags(write=False)
    digest = hashlib.sha256(arr.tobytes()).hexdigest()
    return TerrainInstance(
        spec=spec,
        height_map=arr,
        covers=covers,
        objectives=objectives,
        height_sha256=digest,
    )


def generate_terrain_instance(
    family: TerrainFamily,
    instance_seed: int,
    *,
    bounds: ExperimentBounds | None = None,
) -> TerrainInstance:
    """Generate a deterministic terrain instance from an explicit family rule."""
    sel_bounds = ExperimentBounds() if bounds is None else bounds
    X, Y = _grid_coords(sel_bounds)
    rng = np.random.default_rng(
        int.from_bytes(
            hashlib.sha256(f"{family}:{instance_seed}".encode()).digest()[:8],
            "little",
        )
    )
    Z = np.zeros_like(X, dtype=np.float64)
    covers: list[CoverZone] = []
    objectives: list[ObjectiveZone] = []

    if family == "hills_cover":
        # Two outer vantage hills + one small central LOS knoll so flanking lanes stay open.
        Z += _gaussian(
            X,
            Y,
            float(rng.uniform(2.0, 3.5)),
            float(rng.uniform(2.5, 7.5)),
            1.5,
            1.8,
            0.7,
        )
        Z += _gaussian(
            X,
            Y,
            float(rng.uniform(6.5, 8.0)),
            float(rng.uniform(2.5, 7.5)),
            1.5,
            1.8,
            0.7,
        )
        Z += _gaussian(
            X,
            Y,
            float(rng.uniform(4.5, 5.5)),
            float(rng.uniform(3.0, 7.0)),
            0.8,
            0.9,
            0.45,
        )
        for _ in range(3):
            covers.append(
                CoverZone(
                    x=float(rng.uniform(3.0, 7.0)),
                    y=float(rng.uniform(2.0, 8.0)),
                    radius=float(rng.uniform(0.9, 1.3)),
                    hit_multiplier=0.5,
                )
            )
    elif family == "ridge_flank":
        # Partial ridge leaving wide north/south corridors open for LOS and flanking.
        ridge_x = float(rng.uniform(4.6, 5.4))
        ridge_y = float(rng.uniform(3.2, 6.8))
        Z += _gaussian(X, Y, ridge_x, ridge_y, 0.75, 1.5, 0.85)
        Z += _gaussian(X, Y, 2.5, 10.0 - ridge_y, 1.4, 1.6, 0.55)
        Z += _gaussian(X, Y, 7.5, 10.0 - ridge_y, 1.4, 1.6, 0.55)
        covers.append(
            CoverZone(
                x=float(rng.uniform(3.3, 4.4)),
                y=float(rng.uniform(2.0, 4.0)),
                radius=1.1,
                hit_multiplier=0.5,
            )
        )
        covers.append(
            CoverZone(
                x=float(rng.uniform(5.6, 6.7)),
                y=float(rng.uniform(6.0, 8.0)),
                radius=1.1,
                hit_multiplier=0.5,
            )
        )
    elif family == "asymmetric_highground":
        # Elevated flank plateau with a central bowl so shots from the ridge have clear LOS.
        side_x = float(rng.choice([2.4, 7.6]))
        cy = float(rng.uniform(3.5, 6.5))
        Z += _gaussian(X, Y, side_x, cy, 1.8, 2.4, 1.0)
        Z += _gaussian(X, Y, 10.0 - side_x, 10.0 - cy, 1.5, 1.8, 0.45)
        covers.append(
            CoverZone(
                x=4.8, y=float(rng.uniform(2.5, 4.2)), radius=1.1, hit_multiplier=0.5
            )
        )
        covers.append(
            CoverZone(
                x=5.2, y=float(rng.uniform(5.8, 7.5)), radius=1.1, hit_multiplier=0.5
            )
        )
        objectives.append(ObjectiveZone(x=5.0, y=5.0, radius=1.3, capture_ticks=14))
    elif family == "valley_scattered_cover":
        # Concave valley: both deployment flanks sit higher than the center (natural LOS).
        Z += _gaussian(X, Y, 1.8, float(rng.uniform(3.5, 6.5)), 1.8, 3.6, 1.1)
        Z += _gaussian(X, Y, 8.2, float(rng.uniform(3.5, 6.5)), 1.8, 3.6, 1.1)
        Z = np.maximum(Z - _gaussian(X, Y, 5.0, 5.0, 1.5, 4.5, 0.3), 0.0)
        for _ in range(4):
            covers.append(
                CoverZone(
                    x=float(rng.uniform(2.6, 7.4)),
                    y=float(rng.uniform(1.8, 8.2)),
                    radius=float(rng.uniform(0.8, 1.2)),
                    hit_multiplier=0.5,
                )
            )
    elif family == "chokepoint_ood":
        # Two flanking pillars creating a clear central corridor + steep side approaches.
        wall_x = float(rng.uniform(4.7, 5.3))
        choke_y = float(rng.uniform(3.8, 6.2))
        Z += _gaussian(X, Y, wall_x, max(choke_y - 3.2, 1.2), 0.8, 1.4, 1.5)
        Z += _gaussian(X, Y, wall_x, min(choke_y + 3.2, 8.8), 0.8, 1.4, 1.5)
        covers.append(
            CoverZone(x=wall_x - 1.2, y=choke_y, radius=1.0, hit_multiplier=0.45)
        )
        covers.append(
            CoverZone(x=wall_x + 1.2, y=choke_y, radius=1.0, hit_multiplier=0.45)
        )
    elif family == "terraced_fortress_ood":
        # Stepped outer terrace bowl around a central objective with cover rings.
        cx = float(rng.uniform(4.6, 5.4))
        cy = float(rng.uniform(4.5, 5.5))
        dist = np.hypot(X - cx, Y - cy)
        Z += np.where(dist > 3.2, 1.0, np.where(dist > 1.8, 0.45, 0.0))
        for angle in np.linspace(0.0, 2.0 * np.pi, 4, endpoint=False):
            covers.append(
                CoverZone(
                    x=float(np.clip(cx + 2.1 * np.cos(angle), 1.5, 8.5)),
                    y=float(np.clip(cy + 2.1 * np.sin(angle), 1.5, 8.5)),
                    radius=0.95,
                    hit_multiplier=0.5,
                )
            )
        objectives.append(ObjectiveZone(x=cx, y=cy, radius=1.2, capture_ticks=14))
    elif family == "pilot_mixed_a":
        # Outer flanks elevated + offset central knoll and cover zones.
        Z += _gaussian(X, Y, 2.2, 3.5, 1.6, 2.2, 0.9)
        Z += _gaussian(X, Y, 7.8, 6.5, 1.6, 2.2, 0.9)
        Z += _gaussian(X, Y, 5.0, 5.2, 0.75, 0.9, 0.45)
        covers.append(CoverZone(x=4.2, y=6.5, radius=1.1, hit_multiplier=0.45))
        covers.append(CoverZone(x=5.8, y=3.5, radius=1.1, hit_multiplier=0.45))
    elif family == "pilot_mixed_b":
        # Concave valley with north/south elevation asymmetry and central cover.
        Z += _gaussian(X, Y, 2.0, 6.8, 1.8, 2.6, 1.0)
        Z += _gaussian(X, Y, 8.0, 3.2, 1.8, 2.6, 1.0)
        Z += _gaussian(X, Y, 5.0, 2.4, 0.7, 1.1, 0.6)
        covers.append(CoverZone(x=4.0, y=3.0, radius=1.1, hit_multiplier=0.45))
        covers.append(CoverZone(x=6.0, y=7.0, radius=1.1, hit_multiplier=0.45))
        objectives.append(ObjectiveZone(x=5.0, y=5.5, radius=1.2, capture_ticks=14))
    else:
        raise ValueError(f"unsupported terrain family: {family!r}")

    spec = TerrainSpec(family=family, instance_seed=instance_seed, bounds=sel_bounds)
    return _finalize_instance(spec, Z, tuple(covers), tuple(objectives))


def apply_intervention(
    base: TerrainInstance,
    intervention: InterventionSpec,
) -> TerrainInstance:
    """Create a derived terrain instance with one local intervention (H5)."""
    X, Y = _grid_coords(base.spec.bounds)
    Z = np.array(base.height_map, dtype=np.float64, copy=True)
    covers = list(base.covers)

    if intervention.kind == "cover":
        if intervention.operation == "add":
            covers.append(
                CoverZone(
                    x=intervention.center_x,
                    y=intervention.center_y,
                    radius=intervention.radius,
                    hit_multiplier=intervention.strength,
                )
            )
        else:
            # Remove closest cover within radius*2, or nearest cover if any exist.
            if covers:
                distances = [
                    np.hypot(c.x - intervention.center_x, c.y - intervention.center_y)
                    for c in covers
                ]
                covers.pop(int(np.argmin(distances)))
    elif intervention.kind == "high_ground":
        bump = _gaussian(
            X,
            Y,
            intervention.center_x,
            intervention.center_y,
            intervention.radius,
            intervention.radius,
            intervention.strength,
        )
        if intervention.operation == "add":
            Z = Z + bump
        else:
            Z = np.maximum(Z - bump, 0.0)
    elif intervention.kind == "rough_slope":
        # High-frequency local steep corrugation affecting slope movement.
        envelope = _gaussian(
            X,
            Y,
            intervention.center_x,
            intervention.center_y,
            intervention.radius,
            intervention.radius,
            intervention.strength,
        )
        corrugation = 0.5 * (
            1.0
            + np.sin(3.5 * (X - intervention.center_x))
            * np.cos(3.5 * (Y - intervention.center_y))
        )
        if intervention.operation == "add":
            Z = Z + envelope * corrugation
        else:
            # Flatten local slopes toward the local mean height inside the disk.
            mask = np.hypot(X - intervention.center_x, Y - intervention.center_y) <= (
                intervention.radius * 1.5
            )
            if np.any(mask):
                local_mean = float(np.mean(Z[mask]))
                weight = np.clip(envelope / max(intervention.strength, 1e-6), 0.0, 1.0)
                Z = Z * (1.0 - weight) + local_mean * weight
    else:
        raise ValueError(f"unsupported intervention kind: {intervention.kind!r}")

    derived_spec = TerrainSpec(
        family=base.spec.family,
        instance_seed=base.spec.instance_seed,
        intervention_id=intervention.intervention_id,
        intervention_kind=intervention.kind,
        bounds=base.spec.bounds,
    )
    return _finalize_instance(derived_spec, Z, tuple(covers), base.objectives)


def build_h5_interventions() -> tuple[InterventionSpec, ...]:
    """Pre-defined 24 local interventions (8 cover, 8 high_ground, 8 rough_slope)."""
    coords_add = ((3.5, 3.0), (3.5, 7.0), (5.0, 5.0), (6.5, 5.0))
    coords_rem = ((3.5, 5.0), (5.0, 3.0), (5.0, 7.0), (6.5, 3.0))
    items: list[InterventionSpec] = []
    for idx, (cx, cy) in enumerate(coords_add):
        items.append(
            InterventionSpec(f"cover_add_{idx}", "cover", "add", cx, cy, 1.1, 0.45)
        )
    for idx, (cx, cy) in enumerate(coords_rem):
        items.append(
            InterventionSpec(f"cover_rem_{idx}", "cover", "remove", cx, cy, 1.1, 0.45)
        )
    for idx, (cx, cy) in enumerate(coords_add):
        items.append(
            InterventionSpec(
                f"highground_add_{idx}", "high_ground", "add", cx, cy, 1.3, 1.2
            )
        )
    for idx, (cx, cy) in enumerate(coords_rem):
        items.append(
            InterventionSpec(
                f"highground_rem_{idx}", "high_ground", "remove", cx, cy, 1.3, 1.2
            )
        )
    for idx, (cx, cy) in enumerate(coords_add):
        items.append(
            InterventionSpec(
                f"roughslope_add_{idx}", "rough_slope", "add", cx, cy, 1.4, 1.6
            )
        )
    for idx, (cx, cy) in enumerate(coords_rem):
        items.append(
            InterventionSpec(
                f"roughslope_rem_{idx}", "rough_slope", "remove", cx, cy, 1.4, 1.6
            )
        )
    return tuple(items)
