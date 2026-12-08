"""Phase 0-5 surrogate model data generation and SAEA experiment infrastructure."""

from experiments.surrogate_v1.config import (
    DEFAULT_UNITS_2V2,
    BudgetAllocation,
    ExperimentBounds,
    FrozenExperimentConfig,
    PrimaryConfig,
    UnitRoleSpec,
)
from experiments.surrogate_v1.placement_grid import (
    DiscretePlacement,
    PlacementGrid,
    default_placement_grid,
)
from experiments.surrogate_v1.seeds import SeedPlan, default_seed_plan
from experiments.surrogate_v1.terrains import (
    INTERVENTION_KINDS,
    TERRAIN_FAMILIES,
    InterventionSpec,
    TerrainInstance,
    TerrainSpec,
    build_h5_interventions,
    generate_terrain_instance,
)

__all__ = [
    "BudgetAllocation",
    "DEFAULT_UNITS_2V2",
    "DiscretePlacement",
    "ExperimentBounds",
    "FrozenExperimentConfig",
    "INTERVENTION_KINDS",
    "InterventionSpec",
    "PlacementGrid",
    "PrimaryConfig",
    "SeedPlan",
    "TERRAIN_FAMILIES",
    "TerrainInstance",
    "TerrainSpec",
    "UnitRoleSpec",
    "build_h5_interventions",
    "default_placement_grid",
    "default_seed_plan",
    "generate_terrain_instance",
]
