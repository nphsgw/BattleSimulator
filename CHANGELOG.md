# ChangeLog

All notable changes to this project will be documented in this file.

## [Unreleased]
### Added
- Dataset rows hold `scenario_json`, `initial_units`, `resolved_bounds` and `replayable`;
  terrain arrays go to `<output>.terrain.npz`, and optionally events to
  `<output>.events.jsonl` (`include_events=True`, `simulate_k(record_events=True)`).
- `validate_export()` checks a written table against its terrain archive.
- Scenario input `units` gives inline unit stats and team IDs instead of `database`.

### Changed
- Rules version is now `1.2`. When `line_of_sight` is enabled and a unit is in range
  with no regular move intent but its line of sight to the current target is blocked,
  it attempts a deterministic 1-step reposition across 5 directions (forward, diagonal
  forward, lateral) to clear LOS, reduce maximum terrain obstruction, or close
  distance, using a `stable_id`-based lateral tie-break. Rows made with rules `1.1`
  must not be mixed with `1.2`.
- Dataset schema is now `2.0`. Resuming a `1.0` table is refused.
- `scenario_id` is the SHA-256 of `scenario_json`. It no longer changes with the seed
  when sampled positions expand the bounds, and it now covers team IDs and
  `rules.simultaneous`. `run_batch` derives per-scenario seeds from `scenario_id`
  rather than raw dataclass fields, so `run_batch` seeds and outcomes change; single
  `BattleScenario.run(seed=...)` results do not (rules version stays `1.1`).
- `trial_id` now includes `resolved_bounds` so repeated runs on one `Battle` with
  different expanded bounds do not collide.
- Rules version is now `1.1`. `hit_and_run` only retreats or sidesteps with a strict
  speed and range advantage, and the initial `close_weak` / `highest_threat`
  targeting uses the same scores as in-battle reselection. Rows made with rules
  `1.0` must not be mixed with `1.1`.
- TOML scenarios reject `rules.version` and `rules.cover_hit_multiplier`
  (unknown keys), and validate `position_parameters` per distribution and
  `terrain_resolution >= 1e-8` before running.
- `BattleRules` rejects any `version` other than the code constant.
- `ArmySpec` now validates `position_parameters` per distribution (e.g. a
  fractional binomial `n`), like the TOML boundary.
- Registration order no longer affects `scenario_id`, unit identities, results or
  `scenario_features`, including groups that differ only in AI/doctrine and crowded
  layouts (collision corrections and aggregate sums run in stable-ID order).
- The reference kernel's collision resolution is about 5x faster at 200 units
  (results are bit-identical to the unpruned loop for ordinary speeds).

### Fixed
- Terrain on maps taller than wide (`dim_y > dim_x`, reachable through bounds expansion)
  read past its noise buffer, giving NaN heights and seed-independent results. Square
  and wider maps are bit-identical.

### Removed
- Dataset columns `input_*` and `scenario_features`. `BattleResult.scenario_features`
  stays in memory.
- `BattleRules.cover_hit_multiplier` (it never affected results; use per-cover
  `hit_multiplier`).

## [0.4.0] - 2026-07-25
### Added
- Rules-version-1 simultaneous tactical kernel with explicit seeds, cooldowns,
  line-of-sight, cover, collision, objectives, and auditable events.
- Versioned `BattleResult`, Monte Carlo summaries, resumable batch datasets,
  sensitivity helpers, and surrogate-ready aggregate features.
- Deterministic targeting doctrines and validity/baseline tests.

### Changed
- `Battle.simulate()` keeps its frame return while exposing `result_`.
- `Battle.simulate_k()` keeps its DataFrame return while exposing `results_` and
  randomization controls.
- Terrain and placement randomness now use named generators.

## [0.3.7] - 2020-10-23
### Added
- `Composite` class to create armies with. This holds all the meta information for a unit group.
- `Sampling` class. Lightweight replacement for `Distribution`.
- Optional `tqdm` package support with simulate_k method.

### Changed
- Significant internal cleaning of `Battle` object.
- Optimisations to `simulate_fast` function have lead to
around 20x speed up using `numba` more efficiently.
- Integration of numpy array with heterogenous aligned data type with numba continued.
- Unit tiling significantly improved using lerp over distance minimizations.

### Removed
- `Distribution` class. This was too verbose and has been replaced with `Sampling`.


## [0.3.6] - 2020-02-04
### Added
- Terrains can now be generated using *perlin noise*. This is not only significantly faster for larger maps but generates more attractive background maps.

### Changed
- Large-scale internal adjustments, code cleaning, new folders and files
- Latest versions of `numba` allow for heterogeneous matrix dtypes, allowing for code refactoring for jit sections. Significantly cleaner function arguments.
- adjustments as to how `Terrain` is generated.

## [0.3.5] - 2019-10-18
### Added
- `Terrain`. This is a major expansion giving 3D pseudodepth to animated battles. Depth now influences:
	- Decreased movement speed on hills
	- Increased range of units on hills
	- Increased damage output of units targeting downhill enemies
- Boundary checking for units
- `pip` support
- `CHANGELOG.md` file
- First release on GitHub 0.3.5
- `jitcode` for streamlined `numba` use
- Global `target` functions for initialization
- Armor calculations for units
- `example4.ipynb` to reflect changes

### Changed
- `__init__` file dependencies
- Removed file requirement for `Battle()`
- `Distribution` constructor now accepts copy-constructor of another Distribution
- Made `Battle` attributes properties to protect them

### Removed
- Alternative constructor for `Distribution`


## [0.3.4] - 2019-10-11
### Added
- Integrated terrain background
- Terrain weighting in unit movement calculations

### Changed
- Streamlined `Terrain`, `Distribution` into `Battle` object

### Removed
- `test_move` test suite


## [0.3.2] - 2019-10-07
### Added
- Teaching material
- General *decision-based AI* with `aggressive` and `hit_and_run` options
- `Terrain` definition
- LICENSE.

### Changed
- Size-dependency on quiver-plots to units.
- Streamlined legend
- Memory usage from `M_` object

### Removed
- `set_position` in `Battle`

***

Ensure that any use of this material is appropriately referenced and in compliance with the license.
