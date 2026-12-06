# Surrogate Dataset Contract

Schema version `2.0` stores one row per trial. Required identity fields are
`scenario_id`, `trial_id`, `seed`, `simulator_version`, `rules_version`,
`schema_version`, and `result_schema_version`. Outcome columns are
`termination_reason`, `winner_team_ids`, `winner_team_labels`, `ticks`,
`first_contact_tick`, `total_initial_units`, `total_remaining_units`,
`survival_rate`, `remaining_hp`, `remaining_armor`, `damage_dealt`, `shots`,
`hits`, `kills`, `movement`, `high_ground_ticks`, `cover_ticks`,
`objective_ticks`, and `mean_spatial_dispersion`. Per-team values such as
damage received are stored only in the `team_results` JSON.
Team results, winner IDs, and randomized subsystems are stored as canonical JSON.

## Raw Inputs

The simulator exports inputs without loss and does not design features. Schema `2.0`
has no aggregate input columns: `input_*` and `scenario_features` of schema `1.0` are
removed because they mix all teams (swapping HP between teams gave identical inputs
with opposite winners). `BattleResult.scenario_features` remains in memory and is not
exported.

Every row holds these input columns:

- `scenario_json`: canonical JSON (sorted keys, no whitespace, ASCII) of the normalized
  scenario. `scenario_id` is the SHA-256 hex digest of exactly this string.
- `initial_units`: JSON list of `{stable_id, team_id, unit, x, y}`, one per unit, in
  ascending `stable_id`, holding the positions the trial actually started from. The
  simulator stores positions as float32; each value is that float32 widened exactly
  to a JSON double. `stable_id` is an unsigned 64-bit integer, so read it with a
  parser that keeps integers exact.
- `resolved_bounds`: JSON `[xmin, xmax, ymin, ymax]` the trial actually used. It differs
  from `scenario_json.bounds` when initial positions expanded the battlefield. It is
  included in `trial_id` so repeated runs on a `Battle` with expanded bounds do not
  collide.
- `replayable`: true when `scenario_json` and `seed` alone reproduce the trial (below).

`scenario_json` has the keys `armies`, `units`, `bounds`, `terrain`,
`terrain_resolution`, and `rules`, using the names of the TOML scenario input:

- `armies` is in the canonical group order (allegiance, unit name, explicit positions,
  placement, AI, doctrine weights, count), never registration order.
- `units` holds the stats of the participating unit types, sorted by lowercase name:
  `name`, `allegiance`, `team_id`, `hp`, `armor`, `damage`, `accuracy`, `miss`,
  `movement_speed`, `range`, `attack_interval`, `radius`. The database file path is not
  stored, so a row is independent of the machine that produced it.
- `bounds` is the configured battlefield before any expansion.
- `rules` omits the rules version, which is the row's `rules_version` column.
- It excludes the trial seed and the scenario family, which are row columns.
- An army using a custom `PositionSampler` has `position_sampler` (its `repr()`) in
  place of `position_distribution` and `position_parameters`, and cannot be restored.

**Team IDs.** `team_id` is assigned by first appearance of each `Allegiance` in the unit
database rows, so database row order is an input: it changes team IDs, stable IDs, and
random keys, and therefore results. `team_id` is part of `scenario_json`, so two row
orders that assign different IDs have different `scenario_id` values. Registration
order of armies changes none of this. Team results are in ascending `team_id`.

**Restoring.** When `replayable` is true,
`BattleScenario.from_mapping(json.loads(scenario_json)).run(seed=seed)` gives the same
`trial_id` and results. `BattleScenario` and `run_batch` rows qualify. `replayable` is
false for `Battle.simulate_k` rows (trials mix a root and a trial seed and share bounds
expanded by earlier trials), for a repeated `simulate` on one `Battle` whose bounds were
already expanded, and for scenarios the input model rejects, such as a custom sampler.
The raw inputs of those rows are still exact.

**Coordinates and units.** One tick is `tick_seconds` seconds (1 by default); distances
use one consistent arbitrary unit. `x` and `y` share the coordinates of `bounds`.

## Sidecar Files

Sidecars sit next to the table and take its full name as a prefix.

- `<output>.terrain.npz` (always written): a NumPy archive with one array per trial, keyed
  by `trial_id`, holding the height array the trial actually used, without conversion
  (float64, 2-D, finite). `Z[i, j]` covers the position where `i` maps linearly from
  `resolved_bounds` x onto `0..Z.shape[0]-1` and `j` likewise from y onto
  `0..Z.shape[1]-1`, truncated to an integer. The shape can differ between trials because
  it follows the resolved bounds. Flat terrain (`terrain = null`) is stored as zeros. Load
  it with `allow_pickle=False`.
- `<output>.events.jsonl` (only with `include_events=True`, default off): one JSON object
  per event with `trial_id`, `tick`, `kind`, `actor_id`, `target_id`, `value`, and
  `metadata`, with each trial's events together and in kernel order; the order of the
  trials is unspecified. Exporting events from `simulate_k` results requires `record_events=True` there;
  otherwise the export is refused, since an empty log would look like a quiet battle.

A result without raw inputs cannot become a row: `result_to_record` and `export_results`
refuse it. `export_results` also refuses duplicate `trial_id` values, because the terrain
archive is keyed by them.

`validate_export(filename)` checks a written table against its terrain archive and
reports every problem as a `ValidationIssue` without raising on corrupt files:

- `invalid_table`: the table cannot be read or is missing required columns.
- `invalid_row`: a row fails strict schema, type, finiteness, or JSON checks.
- `duplicate_trial`: a `trial_id` occurs more than once in the table.
- `missing_terrain_file`: the archive does not exist.
- `missing_terrain`: a row has no array.
- `orphan_terrain`: an array has no row.
- `duplicate_terrain`: the archive holds more than one entry for a `trial_id`.
- `invalid_terrain`: an array is not 2-D, not float64, or not finite, or the archive or
  entry cannot be read (the issue has no `trial_id` when the whole archive is unreadable).
- `scenario_id_mismatch`: `scenario_id` is not the digest of `scenario_json`.

Integers are serialized as integers, continuous values as finite floats, and
collections as canonical JSON strings in tabular exports. Missing measurements use
null rather than sentinel numbers. Timeout and stalemate remain separate labels and
must not be converted to wins.

`validate_results` reports every problem rather than stopping at the first, with at
most one `invalid_numeric_state` and one `invalid_survivor_count` per team, and the
order of its issues is unspecified. It reports `invalid_numeric_state` for a team
when `remaining_hp`, `remaining_armor`, `damage_dealt`, `damage_received`,
`movement`, or `spatial_dispersion` is negative or not finite, when
`force_exchange_ratio` is neither null nor a finite non-negative value, or when
`shots`, `hits`, `kills`, `high_ground_ticks`, `cover_ticks`, or `objective_ticks`
is negative. A `remaining_units` outside 0 to `initial_units` is
`invalid_survivor_count` instead. Apart from that bound, relations between quantities
(for example hits against shots) are not checked.

Train, validation, test, and out-of-distribution partitions are made by scenario
family, never only by seed.

A dataset export writes `<output>.manifest.json` next to the table. The runner
records `schema_version`, `result_schema_version`, `rules_version`,
`simulator_version`, `root_seed`, `replicates_per_scenario`, `scenario_families`,
`sampling_method`, `rows`, `terrain_file`, `events_file` (null unless events were
requested), and `package_environment` (Python, numpy, pandas versions). Parameter domains are not known to the runner, which receives expanded
scenarios; the caller supplies them through the `manifest` argument, whose keys are
merged last and not standardized. A resumed run rewrites the manifest with the
current run's `root_seed` and `replicates_per_scenario`, so resuming with different
values leaves the manifest inconsistent with earlier rows; resume with the same
values. `export_results` writes the table and its sidecars but no manifest. The package environment is stored only in the manifest, never in rows.

The version 1 batch runner uses deterministic seed derivation, skips existing trial
IDs when resuming, and writes rows in scenario/trial order. Resuming keeps the arrays and
events of existing rows and drops entries without a row, such as those left by an
interrupted run. It is refused when an existing row has no terrain array, when a table
written with `1.0` is resumed, or when `include_events` disagrees with the existing
events file. Monte Carlo summaries
report sample count and binomial Wilson confidence intervals. Default stopping is a
fixed replicate count. Adaptive stopping is a future extension, not implemented;
if added it must require an explicitly requested confidence width.
