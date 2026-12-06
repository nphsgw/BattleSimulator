"""Validity and sensitivity helpers for simulator and surrogate datasets."""

from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
import zlib
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from battlesim.contracts import (
    DATASET_SCHEMA_VERSION,
    BattleResult,
    TerminationReason,
)
from battlesim.dataset import (
    read_table,
    result_to_record,
    terrain_archive_path,
    wilson_interval,
)


@dataclass(frozen=True)
class ValidationIssue:
    """One machine-readable validity problem."""

    code: str
    message: str
    trial_id: str | None = None


def validate_results(results: Iterable[BattleResult]) -> tuple[ValidationIssue, ...]:
    """Check provenance, numeric bounds, identity, and duplicate trials."""
    materialized = tuple(results)
    issues: list[ValidationIssue] = []
    seen: set[str] = set()
    versions = {(item.rules_version, item.schema_version) for item in materialized}
    if len(versions) > 1:
        issues.append(
            ValidationIssue(
                "mixed_versions",
                "results contain more than one rules/result schema version",
            )
        )
    for result in materialized:
        if result.trial_id in seen:
            issues.append(
                ValidationIssue(
                    "duplicate_trial", "trial_id is duplicated", result.trial_id
                )
            )
        seen.add(result.trial_id)
        team_ids = {team.team_id for team in result.teams}
        if not set(result.winner_team_ids).issubset(team_ids):
            issues.append(
                ValidationIssue(
                    "unknown_winner",
                    "winner is absent from team results",
                    result.trial_id,
                )
            )
        for team in result.teams:
            numeric = (
                team.remaining_hp,
                team.remaining_armor,
                team.damage_dealt,
                team.damage_received,
                team.movement,
                team.spatial_dispersion,
            )
            ratio = team.force_exchange_ratio
            counts = (
                team.shots,
                team.hits,
                team.kills,
                team.high_ground_ticks,
                team.cover_ticks,
                team.objective_ticks,
            )
            if (
                not np.isfinite(numeric).all()
                or min(numeric) < 0
                or (ratio is not None and not (np.isfinite(ratio) and ratio >= 0))
                or min(counts) < 0
            ):
                issues.append(
                    ValidationIssue(
                        "invalid_numeric_state",
                        f"team {team.team_id} has negative or non-finite state",
                        result.trial_id,
                    )
                )
            if not 0 <= team.remaining_units <= team.initial_units:
                issues.append(
                    ValidationIssue(
                        "invalid_survivor_count",
                        f"team {team.team_id} survivor count is outside bounds",
                        result.trial_id,
                    )
                )
    return tuple(issues)


def _terrain_problem(content: bytes) -> str | None:
    try:
        array = np.load(io.BytesIO(content), allow_pickle=False)
    except (OSError, ValueError, EOFError) as error:
        return f"terrain array cannot be read: {error}"
    if array.ndim != 2 or array.dtype != np.float64:
        return f"terrain must be 2-D float64, got {array.ndim}-D {array.dtype}"
    if not np.isfinite(array).all():
        return "terrain contains non-finite values"
    return None


_REQUIRED_EXPORT_COLUMNS = frozenset(
    {
        "schema_version",
        "result_schema_version",
        "rules_version",
        "simulator_version",
        "scenario_family",
        "partition",
        "scenario_id",
        "trial_id",
        "seed",
        "randomized_subsystems",
        "termination_reason",
        "winner_team_ids",
        "winner_team_labels",
        "ticks",
        "first_contact_tick",
        "total_initial_units",
        "total_remaining_units",
        "survival_rate",
        "remaining_hp",
        "remaining_armor",
        "damage_dealt",
        "shots",
        "hits",
        "kills",
        "movement",
        "high_ground_ticks",
        "cover_ticks",
        "objective_ticks",
        "mean_spatial_dispersion",
        "team_results",
        "scenario_json",
        "initial_units",
        "resolved_bounds",
        "replayable",
    }
)
_TERMINATION_REASONS = frozenset(item.value for item in TerminationReason)
_NON_NEGATIVE_INT_COLUMNS = (
    "ticks",
    "total_initial_units",
    "total_remaining_units",
    "shots",
    "hits",
    "kills",
    "high_ground_ticks",
    "cover_ticks",
    "objective_ticks",
)
_NON_NEGATIVE_FLOAT_COLUMNS = (
    "remaining_hp",
    "remaining_armor",
    "damage_dealt",
    "movement",
    "mean_spatial_dispersion",
)
_JSON_LIST_COLUMNS = (
    "randomized_subsystems",
    "winner_team_ids",
    "winner_team_labels",
    "team_results",
    "initial_units",
)


def _is_strict_non_negative_int(value: Any) -> bool:
    return (
        isinstance(value, (int, np.integer))
        and not isinstance(value, (bool, np.bool_))
        and int(value) >= 0
    )


def _is_strict_non_negative_float(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return False
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    number = float(value)
    return math.isfinite(number) and number >= 0.0


def _validate_export_row(row: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    if str(row.get("schema_version")) != DATASET_SCHEMA_VERSION:
        problems.append(f"schema_version must be {DATASET_SCHEMA_VERSION!r}")
    if not _is_strict_non_negative_int(row.get("seed")):
        problems.append("seed must be a non-negative integer")
    if not isinstance(row.get("replayable"), (bool, np.bool_)):
        problems.append("replayable must be a boolean")
    if row.get("termination_reason") not in _TERMINATION_REASONS:
        problems.append("termination_reason is not a valid TerminationReason")
    for col in _NON_NEGATIVE_INT_COLUMNS:
        if not _is_strict_non_negative_int(row.get(col)):
            problems.append(f"{col} must be a non-negative integer")
    first_contact = row.get("first_contact_tick")
    if first_contact is not None and not (
        isinstance(first_contact, (float, np.floating)) and math.isnan(first_contact)
    ):
        if isinstance(first_contact, (float, np.floating)) and math.isfinite(
            float(first_contact)
        ):
            if float(first_contact) < 0 or float(first_contact) != int(first_contact):
                problems.append("first_contact_tick must be null or a non-negative int")
        elif not _is_strict_non_negative_int(first_contact):
            problems.append("first_contact_tick must be null or a non-negative int")
    survival_rate = row.get("survival_rate")
    if (
        not _is_strict_non_negative_float(survival_rate) or float(survival_rate) > 1.0  # type: ignore[arg-type]  # narrowed by _is_strict_non_negative_float
    ):
        problems.append("survival_rate must be a finite float in [0, 1]")
    for col in _NON_NEGATIVE_FLOAT_COLUMNS:
        if not _is_strict_non_negative_float(row.get(col)):
            problems.append(f"{col} must be a finite non-negative number")
    scenario_json = row.get("scenario_json")
    if not isinstance(scenario_json, str):
        problems.append("scenario_json must be a JSON string")
    else:
        try:
            parsed_scenario = json.loads(scenario_json)
            if not isinstance(parsed_scenario, dict):
                problems.append("scenario_json must decode to an object")
        except ValueError:
            problems.append("scenario_json is not valid JSON")
    resolved_bounds = row.get("resolved_bounds")
    if not isinstance(resolved_bounds, str):
        problems.append("resolved_bounds must be a JSON string")
    else:
        try:
            bounds = json.loads(resolved_bounds)
            if (
                not isinstance(bounds, list)
                or len(bounds) != 4
                or any(
                    isinstance(v, bool)
                    or not isinstance(v, (int, float))
                    or not math.isfinite(float(v))
                    for v in bounds
                )
                or float(bounds[0]) >= float(bounds[1])
                or float(bounds[2]) >= float(bounds[3])
            ):
                problems.append("resolved_bounds must be [xmin, xmax, ymin, ymax]")
        except ValueError:
            problems.append("resolved_bounds is not valid JSON")
    for col in _JSON_LIST_COLUMNS:
        raw = row.get(col)
        if not isinstance(raw, str):
            problems.append(f"{col} must be a JSON string")
            continue
        try:
            parsed = json.loads(raw)
            if not isinstance(parsed, list):
                problems.append(f"{col} must decode to a list")
        except ValueError:
            problems.append(f"{col} is not valid JSON")
    return problems


def validate_export(filename: str | Path) -> tuple[ValidationIssue, ...]:
    """Check a written table against its terrain archive (docs/dataset-contract.md)."""
    path = Path(filename)
    issues: list[ValidationIssue] = []
    frame: pd.DataFrame | None = None
    try:
        frame = read_table(path)
    except Exception as error:
        issues.append(
            ValidationIssue("invalid_table", f"table cannot be read: {error}")
        )

    row_counts: Counter[str] = Counter()
    if frame is not None:
        missing_columns = sorted(_REQUIRED_EXPORT_COLUMNS - set(frame.columns))
        if missing_columns:
            issues.append(
                ValidationIssue(
                    "invalid_table",
                    f"missing required columns: {', '.join(missing_columns)}",
                )
            )
        if "trial_id" in frame.columns:
            row_counts = Counter(str(trial_id) for trial_id in frame["trial_id"])
            for trial_id, count in row_counts.items():
                if count > 1:
                    issues.append(
                        ValidationIssue(
                            "duplicate_trial", "trial_id is duplicated", trial_id
                        )
                    )
        if not missing_columns:
            for record in frame.to_dict(orient="records"):
                row = {str(key): value for key, value in record.items()}
                trial_id = str(row["trial_id"])
                row_problems = _validate_export_row(row)
                if row_problems:
                    issues.append(
                        ValidationIssue(
                            "invalid_row", "; ".join(row_problems), trial_id
                        )
                    )
                scenario_json = row.get("scenario_json")
                if isinstance(scenario_json, str):
                    digest = hashlib.sha256(scenario_json.encode()).hexdigest()
                    if digest != row.get("scenario_id"):
                        issues.append(
                            ValidationIssue(
                                "scenario_id_mismatch",
                                "scenario_id is not the digest of scenario_json",
                                trial_id,
                            )
                        )

    archive = terrain_archive_path(path)
    if not archive.exists():
        issues.append(
            ValidationIssue("missing_terrain_file", f"{archive} does not exist")
        )
        return tuple(issues)
    entries: Counter[str] = Counter()
    try:
        with zipfile.ZipFile(archive) as stored:
            entries = Counter(stored.namelist())
            for name, count in entries.items():
                trial_id = name.removesuffix(".npy")
                if frame is not None and trial_id not in row_counts:
                    issues.append(
                        ValidationIssue(
                            "orphan_terrain", "terrain array has no row", trial_id
                        )
                    )
                if count > 1:
                    issues.append(
                        ValidationIssue(
                            "duplicate_terrain",
                            "terrain archive repeats this trial_id",
                            trial_id,
                        )
                    )
                try:
                    content = stored.read(name)
                except (
                    zipfile.BadZipFile,
                    OSError,
                    ValueError,
                    EOFError,
                    RuntimeError,
                    zlib.error,
                ) as error:
                    issues.append(
                        ValidationIssue(
                            "invalid_terrain",
                            f"terrain entry cannot be read: {error}",
                            trial_id,
                        )
                    )
                    continue
                problem = _terrain_problem(content)
                if problem is not None:
                    issues.append(ValidationIssue("invalid_terrain", problem, trial_id))
    except (zipfile.BadZipFile, OSError) as error:
        issues.append(
            ValidationIssue("invalid_terrain", f"archive cannot be read: {error}")
        )
        return tuple(issues)
    stored_ids = {name.removesuffix(".npy") for name in entries}
    for trial_id in row_counts:
        if trial_id not in stored_ids:
            issues.append(
                ValidationIssue("missing_terrain", "row has no terrain array", trial_id)
            )
    return tuple(issues)


def monte_carlo_summary(
    results: Sequence[BattleResult],
    *,
    team_id: int,
) -> dict[str, float | int]:
    """Win probability, uncertainty, and common aggregate outcomes."""
    if not results:
        raise ValueError("results must not be empty")
    wins = sum(team_id in result.winner_team_ids for result in results)
    lower, upper = wilson_interval(wins, len(results))
    return {
        "trials": len(results),
        "wins": wins,
        "win_probability": wins / len(results),
        "win_probability_lower": lower,
        "win_probability_upper": upper,
        "mean_ticks": float(np.mean([result.ticks for result in results])),
        "undecided_rate": sum(not result.decided for result in results) / len(results),
    }


def sensitivity_analysis(
    values: Sequence[float],
    evaluator: Callable[[float, int], BattleResult],
    *,
    replicates: int,
    seed: int = 0,
    outcome: Callable[[BattleResult], float] | None = None,
) -> pd.DataFrame:
    """Evaluate a scalar parameter with common replicate seeds."""
    if replicates < 1:
        raise ValueError("replicates must be at least 1")
    measure = (lambda result: float(result.ticks)) if outcome is None else outcome
    rows: list[dict[str, Any]] = []
    for value in values:
        samples = [
            measure(evaluator(value, seed + index)) for index in range(replicates)
        ]
        rows.append(
            {
                "parameter_value": value,
                "replicates": replicates,
                "mean": float(np.mean(samples)),
                "std": float(np.std(samples)),
                "minimum": float(np.min(samples)),
                "maximum": float(np.max(samples)),
            }
        )
    return pd.DataFrame(rows)


def surrogate_frame(
    results: Iterable[BattleResult],
    *,
    scenario_family: str = "default",
) -> pd.DataFrame:
    """Dataset rows plus outcome ratios; input features are the model's to design."""
    frame = pd.DataFrame(
        [
            result_to_record(result, scenario_family=scenario_family)
            for result in results
        ]
    )
    if frame.empty:
        return frame
    frame["hit_rate"] = np.where(
        frame["shots"] > 0, frame["hits"] / frame["shots"], 0.0
    )
    frame["contact_fraction"] = np.where(
        frame["ticks"] > 0,
        frame["first_contact_tick"].fillna(frame["ticks"]) / frame["ticks"],
        0.0,
    )
    return frame
