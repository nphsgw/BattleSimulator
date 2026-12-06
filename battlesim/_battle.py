#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Responsible for creating a Battle object.
"""

import hashlib
import json
import warnings
from collections.abc import Callable
from dataclasses import replace
from numbers import Integral, Real
from typing import Any, cast

import numpy as np
import pandas as pd
from matplotlib import colors
from numpy.typing import NDArray
from pydantic import ValidationError

from battlesim._scenario_input import BattleScenarioInput
from battlesim.contracts import (
    BattleResult,
    BattleRules,
    ResolvedUnit,
    TrialInput,
)
from battlesim.plot._simplot import quiver_fight
from battlesim.randomness import RandomStreams, derive_trial_seed
from battlesim.simulation._tactical import (
    simulate_tactical,
    target_score,
    threat_score,
)
from battlesim.terra import Terrain

from . import _utils
from .__defaults import default_db
from ._version import __version__
from .distrib import Composite, Sampling
from .simulation import _ai as AI
from .simulation import _target

TUPLE4 = tuple[float, float, float, float]


class Battle:
    """
    This 'Battle' object provides the interface for the user of simulating
    a number of Battles.

    Each simulation follows a:
        Load -> Create -> Simulate -> Draw
    flow.
    """

    @staticmethod
    def _validated_seed(seed: int | None) -> int:
        if seed is None:
            return 0
        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise TypeError("seed must be an integer or None")
        normalized = int(seed)
        if normalized < 0:
            raise ValueError("seed must be non-negative")
        return normalized

    def __init__(
        self,
        db: str | dict | pd.DataFrame = default_db(),
        bounds: TUPLE4 = (0.0, 10.0, 0.0, 10.0),
        use_tqdm: bool = True,
        seed: int | None = None,
        rules: BattleRules | None = None,
    ):
        """
        Instantiate this object with a filepath leading to

        Parameters
        -------
        db : str, dict or pandas.DataFrame
            If str: Is filepath to the database object
            If dict or pandas.dataFrame: represents actual data.
            Must contain ["Name", "Allegiance", "HP", "Damage", "Accuracy", "Miss", "Movement Speed", "Range"] columns.
            See bsm.defaults.default_db() for example.
        bounds : tuple (4,)
            The left, right, top and bottom bounds of the battle. Units cannot
            leave these bounds.
        use_tqdm : bool, default=True
            Draws a progressbar with `simulate_k` if tqdm is installed
        """
        if type(use_tqdm) is not bool:
            raise TypeError("use_tqdm must be a boolean")
        if rules is not None and not isinstance(rules, BattleRules):
            raise TypeError("rules must be BattleRules or None")
        self.use_tqdm = use_tqdm
        self.seed = self._validated_seed(seed)
        self.rules = BattleRules() if rules is None else rules
        # assign with checks
        self.db_ = db
        self._M = None
        self._S = None
        self._sim: NDArray[Any] | None = None
        self._result: BattleResult | None = None
        self._results: tuple[BattleResult, ...] = ()
        self.db_.index = self.db_.index.str.lower()
        # initialise a terra
        self._T = Terrain(bounds, res=0.1, form=None)
        # (bounds before expansion, bounds after the latest expansion)
        self._bounds_expansion: tuple[TUPLE4, TUPLE4] | None = None
        # design a list of composites
        self._comps: list[Composite] | None = None
        self._decision_map = {"aggressive": 0, "hit_and_run": 1}

    @staticmethod
    def _generate_M(n: int):
        return np.zeros(
            n,
            dtype=np.dtype(
                [
                    ("id", "u4"),
                    ("target", "u4"),
                    ("x", "f4"),
                    ("y", "f4"),
                    ("hp", "f4"),
                    ("armor", "f4"),
                    ("dmg", "f4"),
                    ("range", "f4"),
                    ("speed", "f4"),
                    ("acc", "f4"),
                    ("dodge", "f4"),
                    ("utype", "u1"),
                    ("team", "u1"),
                    ("ai_func_index", "u1"),
                    ("target_ai_func_index", "u1"),
                    ("stable_id", "u8"),
                    ("cooldown", "f4"),
                    ("attack_interval", "f4"),
                    ("radius", "f4"),
                    ("move_factor", "f4"),
                    ("threat_distance_weight", "f4"),
                    ("threat_durability_weight", "f4"),
                    ("threat_damage_weight", "f4"),
                    ("threat_objective_weight", "f4"),
                ],
                align=True,
            ),
        )

    def _loading_bar(self, k: int):
        if self.use_tqdm and _utils.is_tqdm_installed(False):
            from tqdm import tqdm

            return tqdm(range(k))
        else:
            return range(k)

    def _is_instantiated(self):
        if not self._comps:
            raise AttributeError(
                "'create_army' has not been called - there are no units."
            )

    def _is_simulated(self):
        if self.sim_ is None:
            raise AttributeError(
                "No simulation has occurred, no presense of battle.sim_ object."
            )

    def _plot_simulation(self, func: Callable):
        labels = self.allegiances_.to_dict()
        cols = _utils.slice_loop(colors.BASE_COLORS.keys(), len(self.allegiances_))
        # call plotting function - with or without terra
        if self.T_ is not None:
            Q = func(self.sim_, self.T_, labels, cols)
        else:
            Q = func(self.sim_, None, labels, cols)
        return Q

    def _get_bounds_from_M(self) -> TUPLE4:
        matrix = self.M_
        assert matrix is not None
        xmin, xmax = matrix["x"].min(), matrix["x"].max()
        ymin, ymax = matrix["y"].min(), matrix["y"].max()
        return (
            float(np.floor(xmin)),
            float(np.ceil(xmax)),
            float(np.floor(ymin)),
            float(np.ceil(ymax)),
        )

    def _check_bounds_to_M(self, bounds: TUPLE4) -> None:
        xmin, xmax, ymin, ymax = self._get_bounds_from_M()
        if bounds[0] > xmin:
            raise ValueError(
                "xmin bounds value: {} > unit bound {}".format(bounds[0], xmin)
            )
        if bounds[1] < xmax:
            raise ValueError(
                "xmax bounds value: {} < unit bound {}".format(bounds[1], xmax)
            )
        if bounds[2] > ymin:
            raise ValueError(
                "ymin bounds value: {} > unit bound {}".format(bounds[2], ymin)
            )
        if bounds[3] < ymax:
            raise ValueError(
                "ymax bounds value: {} < unit bound {}".format(bounds[3], ymax)
            )

    def _expand_bounds_to_M(self) -> None:
        """Expand configured bounds only where initial units fall outside them."""
        unit_bounds = self._get_bounds_from_M()
        configured = self.T_.bounds_
        expanded = (
            min(configured[0], unit_bounds[0]),
            max(configured[1], unit_bounds[1]),
            min(configured[2], unit_bounds[2]),
            max(configured[3], unit_bounds[3]),
        )
        if expanded != configured:
            warnings.warn(
                f"Battle bounds expanded from {configured} to {expanded} "
                "to contain initial unit positions.",
                UserWarning,
                stacklevel=2,
            )
            self._bounds_expansion = (self._configured_bounds(), expanded)
            self.T_.bounds_ = expanded

    def _configured_bounds(self) -> TUPLE4:
        """Bounds as configured, before any expansion to contain sampled units."""
        expansion = self._bounds_expansion
        if expansion is not None and expansion[1] == self.T_.bounds_:
            return expansion[0]
        return self.T_.bounds_

    @staticmethod
    def _sample_positions(sampling, n: int, rng: np.random.Generator) -> np.ndarray:
        try:
            return np.asarray(sampling.sample(n, rng=rng))
        except TypeError:
            return np.asarray(sampling.sample(n))

    def _canonical_group_order(self) -> list[int]:
        """Group indices in an order that does not depend on registration order.

        The key covers every Composite field that can change a result, so two groups
        that compare equal here are interchangeable.
        """
        assert self._comps is not None
        comps = self._comps

        def key(index: int) -> tuple[Any, ...]:
            comp = comps[index]
            return (
                str(self.db_.loc[comp.name.lower(), "Allegiance"]),
                comp.name.casefold(),
                tuple(tuple(position) for position in comp.initial_positions or ()),
                repr(comp.pos),
                comp.init_ai,
                comp.rolling_ai,
                comp.decision_ai,
                comp.doctrine_weights,
                comp.n,
            )

        return sorted(range(len(comps)), key=key)

    def _presim(
        self,
        streams: RandomStreams | None = None,
        rules: BattleRules | None = None,
    ) -> None:
        streams = RandomStreams.from_seed(self.seed) if streams is None else streams
        selected_rules = self.rules if rules is None else rules
        self._M = Battle._generate_M(sum(self._unit_n))
        matrix = self._M
        assert matrix is not None
        assert self._comps is not None
        # check that groups exist in army_set
        _seg_start, _seg_end = self._segments
        decision_ai_map = {"aggressive": 0, "hit_and_run": 1}
        target_ai_map = {
            "nearest": 0,
            "random": 1,
            "close_weak": 2,
            "weakest": 3,
            "highest_threat": 4,
            "focus_fire": 5,
            "objective_priority": 6,
        }
        # Unit identities (and therefore RNG keys and tie-breaks) are numbered in the
        # canonical group order, never in registration order.
        first_ordinals: dict[int, int] = {}
        counts: dict[tuple[int, str], int] = {}
        for group_index in self._canonical_group_order():
            group_team = int(
                self.db_.loc[self._unit_roster[group_index], "allegiance_int"]
            )
            group_key = (group_team, self._unit_roster[group_index])
            first_ordinals[group_index] = counts.get(group_key, 0)
            counts[group_key] = first_ordinals[group_index] + self._unit_n[group_index]

        # set initial values.
        for group, (u, n, start, end, comp) in enumerate(
            zip(self._unit_roster, self._unit_n, _seg_start, _seg_end, self._comps)
        ):
            # set mutable M values in larger matrix.
            matrix["hp"][start:end] = self.db_.loc[u, "HP"]
            matrix["armor"][start:end] = self.db_.loc[u, "Armor"]
            matrix["team"][start:end] = self.db_.loc[u, "allegiance_int"]
            matrix["id"][start:end] = group
            matrix["utype"][start:end] = np.argwhere(self.db_.index == u).flatten()[0]
            matrix["range"][start:end] = self.db_.loc[u, "Range"]
            matrix["speed"][start:end] = self.db_.loc[u, "Movement Speed"]
            matrix["dodge"][start:end] = self.db_.loc[u, "Miss"] / 100.0
            matrix["acc"][start:end] = self.db_.loc[u, "Accuracy"] / 100.0
            matrix["dmg"][start:end] = self.db_.loc[u, "Damage"]
            matrix["attack_interval"][start:end] = self.db_.loc[u, "Attack Interval"]
            matrix["radius"][start:end] = self.db_.loc[u, "Radius"]
            matrix["move_factor"][start:end] = 1.0
            (
                matrix["threat_distance_weight"][start:end],
                matrix["threat_durability_weight"][start:end],
                matrix["threat_damage_weight"][start:end],
                matrix["threat_objective_weight"][start:end],
            ) = comp.doctrine_weights
            # ai func index (0 = aggressive, 1 = hit_and_run)
            matrix["ai_func_index"][start:end] = decision_ai_map[comp.decision_ai]
            matrix["target_ai_func_index"][start:end] = target_ai_map[comp.rolling_ai]
            team = int(matrix["team"][start])
            first_ordinal = first_ordinals[group]
            for offset, unit_index in enumerate(range(start, end)):
                identity_text = f"{team}:{u}:{first_ordinal + offset}"
                identity = identity_text.encode()
                matrix["stable_id"][unit_index] = int.from_bytes(
                    hashlib.sha256(identity).digest()[:8], "little"
                )
                if comp.initial_positions is None:
                    matrix["x"][unit_index] = self._sample_positions(
                        comp.pos,
                        1,
                        streams.keyed_generator("placement", f"{identity_text}:x"),
                    )[0]
                    matrix["y"][unit_index] = self._sample_positions(
                        comp.pos,
                        1,
                        streams.keyed_generator("placement", f"{identity_text}:y"),
                    )[0]
                else:
                    x, y = comp.initial_positions[offset]
                    matrix["x"][unit_index] = x
                    matrix["y"][unit_index] = y

        # Preserve configured bounds, expanding only where positions fall outside.
        self._expand_bounds_to_M()
        # Assign initial targets without index-order noise.
        for group, (start, end) in enumerate(zip(_seg_start, _seg_end)):
            init_ai = self._comps[group].init_ai
            for actor in range(start, end):
                enemies = np.where(matrix["team"] != matrix["team"][actor])[0]
                if init_ai == "random":
                    ordered = enemies[np.argsort(matrix["stable_id"][enemies])]
                    target_rng = streams.keyed_generator(
                        "targeting", int(matrix["stable_id"][actor])
                    )
                    target = int(ordered[int(target_rng.integers(ordered.size))])
                else:
                    dx = matrix["x"][enemies] - matrix["x"][actor]
                    dy = matrix["y"][enemies] - matrix["y"][actor]
                    distance = (dx * dx) + (dy * dy)
                    if init_ai == "weakest":
                        score = matrix["hp"][enemies] + matrix["armor"][enemies]
                    elif init_ai == "close_weak":
                        # Same scores as in-battle reselection (_tactical.py).
                        score = target_score(matrix, actor, enemies)
                    elif init_ai == "highest_threat":
                        score = -threat_score(matrix, actor, enemies, selected_rules)
                    elif init_ai == "objective_priority" and selected_rules.objectives:
                        objective_distance = np.full(enemies.shape[0], np.inf)
                        for objective in selected_rules.objectives:
                            objective_distance = np.minimum(
                                objective_distance,
                                (matrix["x"][enemies] - objective.x) ** 2
                                + (matrix["y"][enemies] - objective.y) ** 2,
                            )
                        score = objective_distance
                    else:
                        score = distance
                    minimum = float(np.min(score))
                    tied = enemies[np.isclose(score, minimum, rtol=1e-7, atol=1e-9)]
                    target = int(tied[np.argmin(matrix["stable_id"][tied])])
                matrix["target"][actor] = target

    def _normalized_army(self, comp: Composite) -> dict[str, Any]:
        positions = comp.initial_positions
        army: dict[str, Any] = {
            "name": comp.name.lower(),
            "count": int(comp.n),
            "initial_positions": (
                None
                if positions is None
                else [{"x": float(x), "y": float(y)} for x, y in positions]
            ),
            "init_ai": comp.init_ai,
            "rolling_ai": comp.rolling_ai,
            "decision_ai": comp.decision_ai,
            "doctrine_weights": [float(weight) for weight in comp.doctrine_weights],
        }
        sampler = comp.pos
        if isinstance(sampler, Sampling) and all(
            isinstance(arg, Real)
            and not isinstance(arg, (bool, np.bool_))
            and np.isfinite(float(arg))
            for arg in sampler.args
        ):
            army["position_distribution"] = sampler.name
            army["position_parameters"] = [
                float(cast(Real, arg)) for arg in sampler.args
            ]
        else:
            army["position_sampler"] = repr(sampler)
        return army

    def _normalized_scenario(self, rules: BattleRules) -> dict[str, Any]:
        """The scenario as stored in `scenario_json` (docs/dataset-contract.md)."""
        assert self._comps is not None

        def stat(unit_name: str, column: str) -> float:
            return float(cast(Any, self.db_.loc[unit_name, column]))

        return {
            "armies": [
                self._normalized_army(self._comps[index])
                for index in self._canonical_group_order()
            ],
            "units": [
                {
                    "name": unit_name,
                    "allegiance": str(self.db_.loc[unit_name, "Allegiance"]),
                    "team_id": int(
                        cast(Any, self.db_.loc[unit_name, "allegiance_int"])
                    ),
                    "hp": stat(unit_name, "HP"),
                    "armor": stat(unit_name, "Armor"),
                    "damage": stat(unit_name, "Damage"),
                    "accuracy": stat(unit_name, "Accuracy"),
                    "miss": stat(unit_name, "Miss"),
                    "movement_speed": stat(unit_name, "Movement Speed"),
                    "range": stat(unit_name, "Range"),
                    "attack_interval": stat(unit_name, "Attack Interval"),
                    "radius": stat(unit_name, "Radius"),
                }
                for unit_name in sorted(set(self._unit_roster))
            ],
            "bounds": [float(value) for value in self._configured_bounds()],
            "terrain": self.T_.form_,
            "terrain_resolution": float(self.T_.res_),
            "rules": {
                "tick_seconds": float(rules.tick_seconds),
                "max_ticks": int(rules.max_ticks),
                "stalemate_ticks": int(rules.stalemate_ticks),
                "simultaneous": bool(rules.simultaneous),
                "line_of_sight": bool(rules.line_of_sight),
                "collision": bool(rules.collision),
                "slope_movement": bool(rules.slope_movement),
                "covers": [
                    {
                        "x": float(cover.x),
                        "y": float(cover.y),
                        "radius": float(cover.radius),
                        "hit_multiplier": float(cover.hit_multiplier),
                    }
                    for cover in rules.covers
                ],
                "objectives": [
                    {
                        "x": float(objective.x),
                        "y": float(objective.y),
                        "radius": float(objective.radius),
                        "capture_ticks": int(objective.capture_ticks),
                    }
                    for objective in rules.objectives
                ],
            },
        }

    def _scenario_json(self, rules: BattleRules) -> str:
        return json.dumps(
            self._normalized_scenario(rules),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )

    def _scenario_id(self, rules: BattleRules | None = None) -> str:
        selected_rules = self.rules if rules is None else rules
        canonical = self._scenario_json(selected_rules)
        return hashlib.sha256(canonical.encode()).hexdigest()

    def _scenario_json_restores_run(self, scenario_json: str) -> bool:
        """Whether `BattleScenario` can rebuild this scenario from its JSON alone."""
        assert self._comps is not None
        # Group order ties break on repr(), which differs between 1 and 1.0.
        if not all(
            isinstance(comp.pos, Sampling)
            and all(type(arg) is float for arg in comp.pos.args)
            for comp in self._comps
        ):
            return False
        try:
            BattleScenarioInput.model_validate(json.loads(scenario_json))
        except ValidationError:
            return False
        return True

    def _trial_input(
        self,
        matrix: np.ndarray,
        terrain: NDArray[np.float64],
        scenario_json: str,
        *,
        replayable: bool,
        events_recorded: bool,
    ) -> TrialInput:
        """Exact inputs of one trial; `matrix` is its state before the first tick."""
        assert self._comps is not None
        names = np.repeat(np.asarray(self._unit_roster), self._unit_n)
        order = np.argsort(matrix["stable_id"], kind="stable")
        view = terrain.view()
        view.setflags(write=False)
        return TrialInput(
            scenario_json=scenario_json,
            units=tuple(
                ResolvedUnit(
                    stable_id=int(matrix["stable_id"][index]),
                    team_id=int(matrix["team"][index]),
                    unit=str(names[index]),
                    x=float(matrix["x"][index]),
                    y=float(matrix["y"][index]),
                )
                for index in order
            ),
            bounds=(
                float(self.T_.bounds_[0]),
                float(self.T_.bounds_[1]),
                float(self.T_.bounds_[2]),
                float(self.T_.bounds_[3]),
            ),
            terrain=view,
            replayable=replayable,
            events_recorded=events_recorded,
        )

    def _scenario_features(self, matrix: np.ndarray, rules: BattleRules) -> dict:
        """Fixed-length numeric inputs for the first surrogate representation.

        Means are taken in stable-ID order so float32 sums do not depend on the
        array position (registration order).
        """
        matrix = matrix[np.argsort(matrix["stable_id"], kind="stable")]
        return {
            "unit_count": int(matrix.shape[0]),
            "team_count": int(np.unique(matrix["team"]).shape[0]),
            "battlefield_width": float(self.bounds_[1] - self.bounds_[0]),
            "battlefield_height": float(self.bounds_[3] - self.bounds_[2]),
            "objective_count": len(rules.objectives),
            "cover_count": len(rules.covers),
            "mean_hp": float(np.mean(matrix["hp"])),
            "mean_armor": float(np.mean(matrix["armor"])),
            "mean_damage": float(np.mean(matrix["dmg"])),
            "mean_range": float(np.mean(matrix["range"])),
            "mean_speed": float(np.mean(matrix["speed"])),
            "mean_attack_interval": float(np.mean(matrix["attack_interval"])),
            "mean_radius": float(np.mean(matrix["radius"])),
            "mean_threat_distance_weight": float(
                np.mean(matrix["threat_distance_weight"])
            ),
            "mean_threat_durability_weight": float(
                np.mean(matrix["threat_durability_weight"])
            ),
            "mean_threat_damage_weight": float(np.mean(matrix["threat_damage_weight"])),
            "mean_threat_objective_weight": float(
                np.mean(matrix["threat_objective_weight"])
            ),
        }

    @property
    def composition_(self) -> list[Composite]:
        """Determines the composition of the Battle."""
        self._is_instantiated()
        assert self._comps is not None
        return self._comps

    @property
    def n_allegiance_(self) -> pd.Series:
        """Determines the number of teams present in the fight."""
        self._is_instantiated()
        d = {
            "allegiance": [self.db_.loc[u, "Allegiance"] for u, _ in self.army_set_],
            "n": [n for _, n in self.army_set_],
        }
        return pd.DataFrame(d).groupby("allegiance")["n"].sum()

    @property
    def bounds_(self) -> TUPLE4:
        """Determine the bounds of the fight using the Terrain."""
        return self.T_.bounds_

    @bounds_.setter
    def bounds_(self, b: TUPLE4):
        if self.M_ is None:
            warnings.warn(
                "bounds {} set before units are initialised - some may be out-of-bounds".format(
                    b
                ),
                UserWarning,
            )
            self.T_.bounds_ = b
        else:
            self._check_bounds_to_M(b)
            self.T_.bounds_ = b
        self._bounds_expansion = None

    @property
    def M_(self) -> np.ndarray | None:
        """The mutable (updatable) matrix information."""
        return self._M

    @property
    def sim_(self):
        """The simulation object."""
        return self._sim

    @property
    def result_(self) -> BattleResult | None:
        """Structured result from the most recent simulation."""
        return self._result

    @property
    def results_(self) -> tuple[BattleResult, ...]:
        """Structured results from the most recent repeated simulation."""
        return self._results

    @property
    def db_(self) -> pd.DataFrame:
        """The datafiles storing information on each unit."""
        return self._db

    @db_.setter
    def db_(self, db_n: str | dict | pd.DataFrame):
        if isinstance(db_n, str):
            self._db = _utils.import_and_check_unit_file(db_n)
        elif isinstance(db_n, dict):
            self._db = pd.DataFrame(db_n)
            _utils.check_unit_file(self._db)
            _utils.preprocess_unit_file(self._db)
        elif isinstance(db_n, pd.DataFrame):
            self._db = db_n.copy()
            _utils.check_unit_file(self._db)
            _utils.preprocess_unit_file(self._db)
        else:
            raise ValueError(
                "'db' must be of type [str, dict, pd.DataFrame], not {}".format(
                    type(db_n)
                )
            )

    @property
    def T_(self) -> Terrain:
        """Attribute to the Terrain object."""
        return self._T

    @property
    def army_set_(self):
        """A list of unit rosters and counts."""
        self._is_instantiated()
        return tuple(zip(self._unit_roster, self._unit_n))

    @property
    def n_armies_(self) -> int:
        """The number of army types."""
        self._is_instantiated()
        return len(self._unit_roster)

    @property
    def allegiances_(self):
        """The allegiances participating in the current army composition."""
        teams = np.unique(self._teams)
        return (
            self.db_[["Allegiance", "allegiance_int"]]
            .loc[lambda frame: frame["allegiance_int"].isin(teams)]
            .drop_duplicates()
            .set_index("allegiance_int")["Allegiance"]
            .sort_index()
        )

    @property
    def _segments(self):
        _seg_end = np.cumsum(self._unit_n)
        _seg_start = np.hstack((np.array([0], dtype=int), _seg_end[:-1]))
        return _seg_start, _seg_end

    @property
    def _teams(self) -> np.ndarray:
        self._is_instantiated()
        return np.asarray(
            [self.db_.loc[u, "allegiance_int"] for u in self._unit_roster]
        )

    def create_army(self, army_set: list[Composite] | tuple[Composite, ...]):
        """
        Armies are groupings of (<'Unit Type'>, <number of units>). You can
        create one or more of these.

        We make use of the dataset (`db`) with army_set.

        We create the 'M' matrix, which is directly fed into any 'simulation' function.

        Parameters
        -------
        army_set : list of Composite
            A list of 'army groups' given as ('Unit Type', number of units)

        Returns self
        -------
        self
        """
        if not isinstance(army_set, (list, tuple)):
            raise TypeError("`army_set` must be a List/Tuple of Composites")

        if not all(isinstance(a, Composite) for a in army_set):
            raise TypeError("all instances within `army_set` must be composites.")
        if not army_set:
            raise ValueError("`army_set` must contain at least one Composite")

        for composite in army_set:
            if not isinstance(composite.name, str):
                raise TypeError("Composite.name must be a string")
            if isinstance(composite.n, bool) or not isinstance(composite.n, Integral):
                raise TypeError("Composite.n must be an integer")
            if composite.n < 1:
                raise ValueError("Composite.n must be at least 1")
            if composite.decision_ai not in AI.get_function_names():
                raise ValueError(
                    f"unsupported decision_ai: {composite.decision_ai!r}; "
                    f"expected one of {AI.get_function_names()}"
                )
            for field_name, target_ai in (
                ("init_ai", composite.init_ai),
                ("rolling_ai", composite.rolling_ai),
            ):
                if target_ai not in _target.get_function_names():
                    raise ValueError(
                        f"unsupported {field_name}: {target_ai!r}; "
                        f"expected one of {_target.get_function_names()}"
                    )

        normalized_groups = [
            (composite.name.lower(), composite.n) for composite in army_set
        ]
        _utils.check_groups_in_db(normalized_groups, self.db_)

        self._comps = list(army_set)
        # assign unit roster, n for roster
        self._unit_roster = [u.name.lower() for u in army_set]
        self._unit_n = [u.n for u in army_set]
        self._M = None
        self._sim = None
        self._result = None
        self._results = ()
        return self

    def apply_terrain(self, t: str | Terrain | None = None, res: float = 0.1):
        """
        Applies a Z-plane to the map that the Battle is occuring on by creating
        a bsm.Terrain object.

        Parameters
        -------
        t : str or bsm.Terrain
            Choose from [None, 'grid', 'contour']. Default is None. Contour looks
            the best. Decides how big/resolution to make the terra based on the
            initialized positions of units.
        res : float
            The resolution to use for the map

        Returns
        -------
        self
        """
        self._is_instantiated()

        if isinstance(t, Terrain):
            self._T = t
            self._bounds_expansion = None
            return self
        elif t in [None, "grid", "contour"]:
            # add function to t
            self.T_.res_ = res
            self.T_.form_ = t
            return self
        else:
            raise ValueError("'t' must be [grid, contour, None]")

    def set_bounds(self, bounds: TUPLE4):
        """
        Sets the boundaries of the Battle. If not initialised, this is OK but may
        produce errors down-the-line.

        Parameters
        -------
        bounds : tuple, list (4,)
            the (left, right, top, bottom) dimensions of the simulation.

        Returns
        -------
        self
        """
        self.bounds_ = bounds
        return self

    def simulate(
        self,
        verbose: int = 0,
        *,
        seed: int | None = None,
        rules: BattleRules | None = None,
    ):
        """
        Runs the 'simulate_battle' algorithm. Creates and passes a copy to simulate..

        Returns np.ndarray of frames.
        """
        selected_seed = self.seed if seed is None else self._validated_seed(seed)
        if rules is not None and not isinstance(rules, BattleRules):
            raise TypeError("rules must be BattleRules or None")
        selected_rules = self.rules if rules is None else rules
        self._is_instantiated()
        # check for multiple teams
        if np.unique(self._teams).shape[0] <= 1:
            warnings.warn(
                "Simulation halted - There is only one team present.", UserWarning
            )
            return self.sim_

        # An earlier run on this Battle may already have widened the bounds.
        starts_from_configured = self.T_.bounds_ == self._configured_bounds()
        # set up M matrix from composition info
        streams = RandomStreams.from_seed(selected_seed)
        self._presim(streams, selected_rules)
        matrix = self.M_
        assert matrix is not None
        # re-generate terrain.
        self.T_.generate(rng=streams.generator("terrain"))
        generated_terrain = self.T_.Z_
        assert generated_terrain is not None
        scenario_json = self._scenario_json(selected_rules)
        trial_input = self._trial_input(
            matrix,
            generated_terrain,
            scenario_json,
            replayable=starts_from_configured
            and self._scenario_json_restores_run(scenario_json),
            events_recorded=True,
        )
        run = simulate_tactical(
            matrix,
            self.T_,
            rules=selected_rules,
            streams=streams,
            scenario_id=self._scenario_id(selected_rules),
            simulator_version=__version__,
            randomized_subsystems=(
                ("terrain", "combat")
                if all(comp.initial_positions is not None for comp in self.composition_)
                else ("placement", "terrain", "combat")
            ),
            scenario_features=self._scenario_features(matrix, selected_rules),
            team_labels={
                int(team): str(label) for team, label in self.allegiances_.items()
            },
        )
        result = replace(run.result, trial_input=trial_input)
        self._sim = run.frames
        self._result = result
        self._results = (result,)
        return self.sim_

    def simulate_k(
        self,
        k: int = 10,
        *,
        seed: int | None = None,
        randomize: tuple[str, ...] = ("combat",),
        record_events: bool = False,
    ):
        """
        Runs the 'simulate_battle' algorithm 'k' times. Creates and passes a copy
        to simulate.

        Parameters
        --------
        k : int
            The number of iterations. Must be at least 1.
        record_events : bool, default=False
            Keep each trial's event log, as a dataset export with events requires.
        **kwargs : dict
            keyword arguments to pass to simulate_battle.

        Returns
        -------
        runs : pd.DataFrame
            The iteration (k), with the team victorious, and number of units remaining

        Returns the victory for each k iteration, for each team.
        """
        if isinstance(k, bool) or not isinstance(k, Integral):
            raise TypeError("'k' must be an integer")
        if seed is not None:
            self._validated_seed(seed)
        if not isinstance(randomize, tuple) or not all(
            isinstance(name, str) for name in randomize
        ):
            raise TypeError("randomize must be a tuple of strings")
        if type(record_events) is not bool:
            raise TypeError("record_events must be a boolean")
        self._is_instantiated()
        allowed_randomization = {"placement", "terrain", "combat"}
        unknown = set(randomize) - allowed_randomization
        if unknown:
            raise ValueError(f"unknown randomize subsystem(s): {sorted(unknown)}")
        if k < 1:
            raise ValueError("'k' must be at least 1")
        else:
            # check for multiple teams
            if np.unique(self._teams).shape[0] <= 1:
                warnings.warn(
                    "Simulation halted - There is only one team present.", UserWarning
                )
                return self.sim_

            # now handles J teams (thanks kmcnayr @ https://github.com/gregparkes/BattleSimulator/issues/4)
            runs = np.zeros((k, np.unique(self._teams).shape[0]), dtype=np.int64)
            root_seed = self.seed if seed is None else self._validated_seed(seed)
            fixed_streams = RandomStreams.from_seed(root_seed)
            self._presim(fixed_streams)
            initialized_matrix = self.M_
            assert initialized_matrix is not None
            fixed_matrix = np.copy(initialized_matrix)
            self.T_.generate(rng=fixed_streams.generator("terrain"))
            generated_terrain = self.T_.Z_
            assert generated_terrain is not None
            fixed_terrain = np.copy(generated_terrain)
            results: list[BattleResult] = []

            for i in self._loading_bar(k):
                trial_seed = derive_trial_seed(root_seed, i)
                streams = RandomStreams.for_trial(
                    root_seed=root_seed,
                    trial_seed=trial_seed,
                    randomized=set(randomize),
                )
                randomize_placement = "placement" in randomize and any(
                    comp.initial_positions is None for comp in self.composition_
                )
                if randomize_placement:
                    self._presim(streams)
                    randomized_matrix = self.M_
                    assert randomized_matrix is not None
                    matrix = np.copy(randomized_matrix)
                else:
                    matrix = np.copy(fixed_matrix)
                if "terrain" in randomize:
                    self.T_.generate(rng=streams.generator("terrain"))
                    trial_terrain = self.T_.Z_
                    assert trial_terrain is not None
                else:
                    self.T_._Z = np.copy(fixed_terrain)
                    trial_terrain = fixed_terrain
                trial_input = self._trial_input(
                    matrix,
                    trial_terrain,
                    self._scenario_json(self.rules),
                    replayable=False,
                    events_recorded=record_events,
                )
                run = simulate_tactical(
                    matrix,
                    self.T_,
                    rules=self.rules,
                    streams=streams,
                    scenario_id=self._scenario_id(),
                    simulator_version=__version__,
                    record_events=record_events,
                    randomized_subsystems=tuple(
                        name
                        for name in randomize
                        if name != "placement" or randomize_placement
                    ),
                    scenario_features=self._scenario_features(matrix, self.rules),
                    team_labels={
                        int(team): str(label)
                        for team, label in self.allegiances_.items()
                    },
                )
                results.append(replace(run.result, trial_input=trial_input))
                runs[i, :] = [team.remaining_units for team in run.result.teams]
            self._results = tuple(results)
            self._result = results[-1]
            return pd.DataFrame(runs, columns=self.allegiances_.values)

    def sim_jupyter(self, func: Callable = quiver_fight, create_html: bool = False):
        """
        This convenience method uses any saved 'sim_' object to generate the code
        to output to a Jupyter Notebook. Once must simply then do:

            HTML(battle.sim_jupyter())

        And hey presto, it should all work!

        Parameters
        --------
        func : function, optional
            The plot function to call, by default is bsm.quiver_fight()
        create_html : bool, optional
            Decides whether to return the object directly, or create HTML to then use HTML()

        Returns
        -------
        s : str/object
            HTML code to feed into HTML(s)
        """
        self._is_simulated()
        # call plotting function - with
        Q = self._plot_simulation(func)

        if create_html:
            return Q.to_jshtml()
        else:
            return Q

    def sim_export(
        self,
        filename: str = "example_sim.gif",
        func: Callable = quiver_fight,
        writer: str = "pillow",
    ):
        """
        This convenience method uses any saved 'sim_' object to generate the code
        to export into a gif file.

        Parameters
        -------
        filename : str, optional
            The name of the file to output. Must end in .gif
        func : function, optional
            The plot function to call, by default is bsm.quiver_fight()
        writer : str, optional
            The type of writer to pass to funcanimation.save(). This might
            need to be tweaked on your system.
            Accepts ['imagemagick', 'ffmpeg', 'pillow']

        Returns
        -------
        None
        """
        self._is_simulated()
        # append to end if not present
        if not filename.endswith(".gif"):
            filename += ".gif"

        # call simulation
        Q = self._plot_simulation(func)

        # save
        Q.save(filename, writer=writer)
        return

    def __repr__(self) -> str:
        if self.M_ is None:
            return "bsm.Battle(init=False)"
        elif self.sim_ is None:
            return "bsm.Battle(init=True, n_armies={}, simulated=False)".format(
                self.n_armies_
            )
        else:
            return "bsm.Battle(init=True, n_armies={}, simulated=True)".format(
                self.n_armies_
            )
