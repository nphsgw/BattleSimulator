# Tactical Model Contract

## Inputs

The canonical scenario contains armies, battlefield bounds, terrain, seed,
`max_ticks`, rules version, and optional objectives. Units use HP, armor, damage,
accuracy, dodge, movement speed, range, attack interval, and radius. Numeric units
are interpreted consistently within a scenario; one tick is one second.

Each army may provide one explicit `(x, y)` position per unit. Explicit positions
replace placement-distribution sampling, must be finite and inside the battlefield
bounds, and participate in `scenario_id`.

`scenario_id` is the SHA-256 digest of the normalized scenario's canonical JSON
(`scenario_json` in `docs/dataset-contract.md`) and excludes the trial seed, so every
trial of one scenario shares it. It uses the configured bounds, not bounds expanded by
sampled positions, and includes unit stats and team IDs. It excludes the rules version;
`trial_id` combines the scenario ID, seed, rules version, randomized subsystem set,
and resolved bounds.

## Random Streams

A root `SeedSequence` deterministically derives named streams for placement, terrain,
targeting, action, hit, damage, and batch sampling. Stream names and their order are
part of rules version 1. Adding draws to one subsystem must not perturb another.

## Result

`BattleResult` records schema/rules/simulator versions, scenario and trial IDs,
seed, ticks, termination reason, zero or more winner team IDs, per-team remaining
units/HP/armor, aggregate combat metrics, and an event log.
It also records fixed-length numeric scenario features, including doctrine weights,
in memory only; these aggregates are not exported.

Each result from `Battle` carries its `trial_input` in memory: the normalized scenario
JSON, the resolved initial units in stable-ID order, the resolved bounds, and the terrain
array. `to_dict()` omits it and it does not take part in equality, so the result schema
stays `1.0`. Dataset rows and sidecars are written from it.

The event types in schema version 1 are `move`, `shot`, `hit`, `damage`, `kill`,
`target`, and `objective`. Events contain tick, actor stable ID, optional target ID,
and numeric value. The event sequence does not depend on Composite registration order or array
position: the same scenario and seed give the same sequence. `Battle.simulate` records
events; `Battle.simulate_k` records them only with `record_events=True`.

## Validity Boundary

Translation invariance only applies when units, terrain, bounds, cover, and objectives
are translated together. Scale checks apply only when position, bounds, range, speed,
radius, and terrain resolution are scaled together. HP/damage/range monotonicity is
tested only in isolated micro scenarios and is not claimed as a global tactical law.

Baseline distributions detect unreviewed changes; the legacy baseline is not a
correctness oracle.
