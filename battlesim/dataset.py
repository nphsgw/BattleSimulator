"""Deterministic batch execution and surrogate-ready tabular exports."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import zipfile
from contextlib import nullcontext
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from types import TracebackType
from typing import Any, ContextManager, Hashable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from battlesim._version import __version__
from battlesim.contracts import (
    DATASET_SCHEMA_VERSION,
    RESULT_SCHEMA_VERSION,
    RULES_VERSION,
    BattleResult,
    BattleRules,
)
from battlesim.randomness import derive_trial_seed
from battlesim.scenario import BattleScenario


def _package_environment() -> dict[str, str]:
    """Versions recorded in the manifest only, never in dataset rows."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }


def wilson_interval(
    successes: int, trials: int, z: float = 1.96
) -> tuple[float, float]:
    """Binomial Wilson score interval."""
    if trials < 1:
        raise ValueError("trials must be at least 1")
    if not 0 <= successes <= trials:
        raise ValueError("successes must be in [0, trials]")
    proportion = successes / trials
    denominator = 1 + (z * z / trials)
    centre = (proportion + (z * z / (2 * trials))) / denominator
    margin = (
        z
        * np.sqrt(
            (proportion * (1 - proportion) / trials) + (z * z / (4 * trials * trials))
        )
        / denominator
    )
    return float(centre - margin), float(centre + margin)


_TABLE_SUFFIXES = {".csv", ".jsonl", ".ndjson", ".parquet"}
_TEXT_ID_COLUMNS: dict[Hashable, type[str] | type[object]] = {
    "schema_version": str,
    "result_schema_version": str,
    "rules_version": str,
    "simulator_version": str,
    "scenario_family": str,
    "partition": str,
    "scenario_id": str,
    "trial_id": str,
    "seed": object,
    "randomized_subsystems": str,
    "termination_reason": str,
    "winner_team_ids": str,
    "winner_team_labels": str,
    "team_results": str,
    "scenario_json": str,
    "initial_units": str,
    "resolved_bounds": str,
}
_UINT64_MAX = (1 << 64) - 1


def _try_uint64_seed(series: pd.Series) -> pd.Series:
    """Keep exact 64-bit integer seeds without promoting to float64."""
    parsed: list[int] = []
    for value in series:
        if isinstance(value, (bool, np.bool_)):
            return series
        if isinstance(value, (int, np.integer)):
            number = int(value)
        elif isinstance(value, str) and value.isdigit():
            number = int(value)
        else:
            return series
        if not 0 <= number <= _UINT64_MAX:
            return series
        parsed.append(number)
    return pd.Series(parsed, index=series.index, dtype="uint64")


def _normalize_seed_column(frame: pd.DataFrame) -> pd.DataFrame:
    if "seed" in frame.columns and not frame.empty:
        frame = frame.copy()
        frame["seed"] = _try_uint64_seed(frame["seed"])
    return frame


def terrain_archive_path(table: Path) -> Path:
    return table.with_name(table.name + ".terrain.npz")


def events_file_path(table: Path) -> Path:
    return table.with_name(table.name + ".events.jsonl")


def _check_table_suffix(path: Path) -> None:
    if path.suffix.casefold() not in _TABLE_SUFFIXES:
        raise ValueError("dataset filename must end in .csv, .jsonl, or .parquet")


def read_table(path: Path) -> pd.DataFrame:
    """Read a dataset table, keeping hexadecimal IDs as text and seeds exact."""
    _check_table_suffix(path)
    suffix = path.suffix.casefold()
    if suffix == ".csv":
        frame = pd.read_csv(path, dtype=_TEXT_ID_COLUMNS)
        return _normalize_seed_column(frame)
    if suffix == ".parquet":
        return _normalize_seed_column(pd.read_parquet(path))
    rows: list[Any] = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    for col in ("scenario_id", "trial_id"):
        if col in frame.columns:
            frame[col] = frame[col].astype(str)
    return _normalize_seed_column(frame)


def _write_table(frame: pd.DataFrame, path: Path) -> None:
    _check_table_suffix(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.casefold()
    if suffix == ".csv":
        frame.to_csv(path, index=False)
    elif suffix == ".parquet":
        frame.to_parquet(path, index=False)
    else:
        frame.to_json(path, orient="records", lines=True)


def _event_lines(result: BattleResult) -> Iterable[str]:
    for event in result.events:
        yield json.dumps(
            {
                "trial_id": result.trial_id,
                "tick": event.tick,
                "kind": event.kind,
                "actor_id": event.actor_id,
                "target_id": event.target_id,
                "value": None if event.value is None else float(event.value),
                "metadata": event.metadata,
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )


class _Sidecars:
    """Writes sidecars beside a table, replacing the old ones only on success.

    Arrays and events go to temporary files as trials finish, so a long batch does
    not hold them in memory. `keep_trial_ids` are the existing rows to carry over.
    """

    def __init__(
        self,
        table: Path,
        *,
        include_events: bool,
        keep_trial_ids: frozenset[str] = frozenset(),
    ) -> None:
        self._terrain = terrain_archive_path(table)
        self._events = events_file_path(table)
        self._terrain_tmp = self._terrain.with_name(self._terrain.name + ".tmp")
        self._events_tmp = self._events.with_name(self._events.name + ".tmp")
        self._include_events = include_events
        self._keep = keep_trial_ids
        self._archive: zipfile.ZipFile | None = None
        self._event_stream: Any = None

    def __enter__(self) -> _Sidecars:
        self._terrain.parent.mkdir(parents=True, exist_ok=True)
        self._archive = zipfile.ZipFile(
            self._terrain_tmp, "w", compression=zipfile.ZIP_DEFLATED
        )
        if self._keep:
            with zipfile.ZipFile(self._terrain) as previous:
                copied: set[str] = set()
                for name in previous.namelist():
                    if name.removesuffix(".npy") in self._keep and name not in copied:
                        copied.add(name)
                        with (
                            previous.open(name) as source,
                            self._archive.open(name, "w", force_zip64=True) as target,
                        ):
                            shutil.copyfileobj(source, target)
        if self._include_events:
            self._event_stream = self._events_tmp.open("w", encoding="utf-8")
            if self._keep:
                with self._events.open(encoding="utf-8") as previous_events:
                    for line in previous_events:
                        if json.loads(line)["trial_id"] in self._keep:
                            self._event_stream.write(line)
        return self

    def add(self, result: BattleResult) -> None:
        assert self._archive is not None and result.trial_input is not None
        with self._archive.open(
            f"{result.trial_id}.npy", "w", force_zip64=True
        ) as stream:
            np.lib.format.write_array(
                stream, np.asarray(result.trial_input.terrain), allow_pickle=False
            )
        if self._event_stream is not None:
            for line in _event_lines(result):
                self._event_stream.write(line + "\n")

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        assert self._archive is not None
        self._archive.close()
        if self._event_stream is not None:
            self._event_stream.close()
        if exc_type is not None:
            self._terrain_tmp.unlink(missing_ok=True)
            self._events_tmp.unlink(missing_ok=True)
            return
        os.replace(self._terrain_tmp, self._terrain)
        if self._include_events:
            os.replace(self._events_tmp, self._events)
        else:
            self._events.unlink(missing_ok=True)


def _check_exportable(result: BattleResult, *, include_events: bool) -> None:
    trial_input = result.trial_input
    if trial_input is None:
        raise ValueError(
            f"trial {result.trial_id} has no trial_input; dataset rows need the raw "
            "inputs that Battle records"
        )
    if include_events and not trial_input.events_recorded:
        raise ValueError(
            f"trial {result.trial_id} recorded no events; run simulate_k with "
            "record_events=True to export them"
        )


def result_to_record(
    result: BattleResult,
    *,
    scenario_family: str = "default",
) -> dict[str, Any]:
    """Flatten aggregate outcomes and raw inputs, preserving per-team JSON."""
    _check_exportable(result, include_events=False)
    trial_input = result.trial_input
    assert trial_input is not None
    teams = [asdict(team) for team in result.teams]
    team_labels = {team.team_id: team.team_label for team in result.teams}
    total_initial = sum(team.initial_units for team in result.teams)
    total_remaining = sum(team.remaining_units for team in result.teams)
    total_hp = sum(team.remaining_hp for team in result.teams)
    total_armor = sum(team.remaining_armor for team in result.teams)
    return {
        "schema_version": DATASET_SCHEMA_VERSION,
        "result_schema_version": result.schema_version,
        "rules_version": result.rules_version,
        "simulator_version": result.simulator_version,
        "scenario_family": scenario_family,
        "partition": scenario_family_partition(scenario_family),
        "scenario_id": result.scenario_id,
        "trial_id": result.trial_id,
        "seed": result.seed,
        "randomized_subsystems": json.dumps(result.randomized_subsystems),
        "termination_reason": result.termination_reason.value,
        "winner_team_ids": json.dumps(result.winner_team_ids),
        "winner_team_labels": json.dumps(
            [team_labels[team_id] for team_id in result.winner_team_ids]
        ),
        "ticks": result.ticks,
        "first_contact_tick": result.first_contact_tick,
        "total_initial_units": total_initial,
        "total_remaining_units": total_remaining,
        "survival_rate": total_remaining / total_initial if total_initial else 0.0,
        "remaining_hp": total_hp,
        "remaining_armor": total_armor,
        "damage_dealt": sum(team.damage_dealt for team in result.teams),
        "shots": sum(team.shots for team in result.teams),
        "hits": sum(team.hits for team in result.teams),
        "kills": sum(team.kills for team in result.teams),
        "movement": sum(team.movement for team in result.teams),
        "high_ground_ticks": sum(team.high_ground_ticks for team in result.teams),
        "cover_ticks": sum(team.cover_ticks for team in result.teams),
        "objective_ticks": sum(team.objective_ticks for team in result.teams),
        "mean_spatial_dispersion": float(
            np.mean([team.spatial_dispersion for team in result.teams])
        ),
        "team_results": json.dumps(teams, sort_keys=True, separators=(",", ":")),
        "scenario_json": trial_input.scenario_json,
        "initial_units": json.dumps(
            [asdict(unit) for unit in trial_input.units],
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ),
        "resolved_bounds": json.dumps(
            list(trial_input.bounds), separators=(",", ":"), allow_nan=False
        ),
        "replayable": trial_input.replayable,
    }


def export_results(
    results: Iterable[BattleResult],
    filename: str | Path,
    *,
    scenario_families: Mapping[str, str] | None = None,
    include_events: bool = False,
) -> pd.DataFrame:
    """Write CSV, JSONL, or Parquet by suffix, plus the sidecar files."""
    path = Path(filename)
    _check_table_suffix(path)
    family_map = {} if scenario_families is None else scenario_families
    materialized = tuple(results)
    seen: set[str] = set()
    for result in materialized:
        _check_exportable(result, include_events=include_events)
        if result.trial_id in seen:
            raise ValueError(f"trial {result.trial_id} occurs more than once")
        seen.add(result.trial_id)
    frame = _normalize_seed_column(
        pd.DataFrame(
            [
                result_to_record(
                    result,
                    scenario_family=family_map.get(result.scenario_id, "default"),
                )
                for result in materialized
            ]
        )
    )
    with _Sidecars(path, include_events=include_events) as sidecars:
        for result in materialized:
            sidecars.add(result)
    _write_table(frame, path)
    return frame


def _scenario_fingerprint(scenario: BattleScenario) -> int:
    return int.from_bytes(bytes.fromhex(scenario.scenario_id())[:8], "little")


def _check_resume(path: Path, existing: pd.DataFrame, *, include_events: bool) -> None:
    """Refuse a resume that could not produce a consistent dataset."""
    if existing.empty:
        return
    versions = set(existing["schema_version"].astype(str))
    if versions != {DATASET_SCHEMA_VERSION}:
        raise ValueError("refusing to mix rules/schema versions in one dataset")
    archive = terrain_archive_path(path)
    if not archive.exists():
        raise ValueError(f"cannot resume: {archive} does not exist")
    with zipfile.ZipFile(archive) as stored:
        names = {name.removesuffix(".npy") for name in stored.namelist()}
    missing = set(existing["trial_id"]) - names
    if missing:
        raise ValueError(f"cannot resume: {len(missing)} row(s) lack a terrain array")
    if include_events != events_file_path(path).exists():
        raise ValueError(
            "cannot resume: include_events must match whether the dataset has "
            "an events file"
        )


def run_batch(
    scenarios: Iterable[BattleScenario],
    *,
    trials: int,
    seed: int = 0,
    output: str | Path | None = None,
    resume: bool = True,
    manifest: Mapping[str, Any] | None = None,
    include_events: bool = False,
) -> pd.DataFrame:
    """Run scenario families deterministically and optionally resume an export."""
    scenario_list = tuple(scenarios)
    if trials < 1:
        raise ValueError("trials must be at least 1")
    existing = pd.DataFrame()
    existing_trial_ids: set[str] = set()
    existing_versions: set[tuple[str, str]] = set()
    path = Path(output) if output is not None else None
    if path is not None:
        _check_table_suffix(path)
    if resume and path is not None and path.exists():
        existing = read_table(path)
        _check_resume(path, existing, include_events=include_events)
        existing_trial_ids = set(existing.get("trial_id", ()))
        if not existing.empty:
            existing_versions = set(
                zip(
                    existing["rules_version"].astype(str),
                    existing["schema_version"].astype(str),
                    strict=True,
                )
            )

    records: list[dict[str, Any]] = []
    sidecar_context: ContextManager[_Sidecars | None] = (
        nullcontext()
        if path is None
        else _Sidecars(
            path,
            include_events=include_events,
            keep_trial_ids=frozenset(existing_trial_ids),
        )
    )
    with sidecar_context as sidecars:
        for scenario in sorted(
            scenario_list, key=lambda item: (_scenario_fingerprint(item), item.family)
        ):
            scenario_seed = seed ^ _scenario_fingerprint(scenario)
            for trial_index in range(trials):
                trial_seed = derive_trial_seed(scenario_seed, trial_index)
                battle = scenario.run(seed=trial_seed)
                result = battle.result_
                assert result is not None
                result_versions = (result.rules_version, DATASET_SCHEMA_VERSION)
                if existing_versions and result_versions not in existing_versions:
                    raise ValueError(
                        "refusing to mix rules/schema versions in one dataset"
                    )
                if result.trial_id not in existing_trial_ids:
                    records.append(
                        result_to_record(result, scenario_family=scenario.family)
                    )
                    if sidecars is not None:
                        sidecars.add(result)
                    existing_trial_ids.add(result.trial_id)
                    existing_versions.add(result_versions)

    new_frame = _normalize_seed_column(pd.DataFrame(records))
    if existing.empty:
        combined = new_frame
    elif new_frame.empty:
        combined = _normalize_seed_column(existing)
    else:
        combined = pd.concat(
            [_normalize_seed_column(existing), new_frame], ignore_index=True
        )
    if not combined.empty:
        combined = combined.drop_duplicates("trial_id").sort_values(
            ["scenario_id", "trial_id"]
        )
    if path is not None:
        _write_table(combined, path)
        # Mixing versions is refused above, so at most one rules version exists.
        rules_version = next(
            iter({rules for rules, _ in existing_versions}), RULES_VERSION
        )
        manifest_path = path.with_suffix(path.suffix + ".manifest.json")
        manifest_record = {
            "schema_version": DATASET_SCHEMA_VERSION,
            "result_schema_version": RESULT_SCHEMA_VERSION,
            "rules_version": rules_version,
            "simulator_version": __version__,
            "package_environment": _package_environment(),
            "root_seed": seed,
            "replicates_per_scenario": trials,
            "scenario_families": sorted(
                {scenario.family for scenario in scenario_list}
            ),
            "sampling_method": "fixed_replicates",
            "rows": len(combined),
            "terrain_file": terrain_archive_path(path).name,
            "events_file": events_file_path(path).name if include_events else None,
            **({} if manifest is None else dict(manifest)),
        }
        manifest_path.write_text(
            json.dumps(manifest_record, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return combined.reset_index(drop=True)


def expand_parameter_sweep(
    base: BattleScenario,
    parameters: Mapping[str, Sequence[Any]],
) -> tuple[BattleScenario, ...]:
    """Expand top-level or `rules.*` dataclass fields into a deterministic grid."""
    names = tuple(sorted(parameters))
    expanded: list[BattleScenario] = []
    for values in product(*(parameters[name] for name in names)):
        scenario = base
        rules: BattleRules = scenario.rules
        top_level: dict[str, Any] = {}
        for name, value in zip(names, values, strict=True):
            if name.startswith("rules."):
                rules = replace(rules, **{name.removeprefix("rules."): value})
            else:
                top_level[name] = value
        expanded.append(replace(scenario, rules=rules, **top_level))
    return tuple(expanded)


def scenario_family_partition(family: str) -> str:
    """Stable 80/10/5/5 train/validation/test/OOD family partition."""
    bucket = (
        int.from_bytes(hashlib.sha256(family.encode()).digest()[:8], "little") % 100
    )
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "validation"
    if bucket < 95:
        return "test"
    return "ood"
