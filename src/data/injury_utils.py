from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

DEFAULT_ACTIVE_ROSTER_SIZE = 13.0

OUT_STATUSES = {
    "out",
    "inactive",
    "unavailable",
    "suspended",
}
DOUBTFUL_STATUSES = {"doubtful"}
QUESTIONABLE_STATUSES = {"questionable", "game time decision", "gtd"}
PROBABLE_STATUSES = {"probable", "available", "healthy", "active"}

STATUS_IMPACT_MAP = {
    **{status: 1.0 for status in OUT_STATUSES},
    **{status: 0.75 for status in DOUBTFUL_STATUSES},
    **{status: 0.25 for status in QUESTIONABLE_STATUSES},
    **{status: 0.0 for status in PROBABLE_STATUSES},
}

INJURY_FEATURE_COLUMNS = [
    "injury_report_available",
    "unavailable_player_count",
    "questionable_player_count",
    "doubtful_player_count",
    "out_player_count",
    "missing_usage_weight",
    "missing_minutes_weight",
    "adjusted_active_roster_size",
    "redistributed_usage_factor",
]


def candidate_injury_paths(project_root: Path) -> list[Path]:
    """Return the default optional injury-report locations for this project."""
    external_dir = project_root / "data" / "external"
    return [
        external_dir / "injury_reports.parquet",
        external_dir / "injury_reports.csv",
    ]


def resolve_injury_report_path(
    project_root: Path,
    injury_report_path: Path | None = None,
) -> Path | None:
    """Resolve an explicit or default injury report path if one exists."""
    if injury_report_path is not None:
        return injury_report_path if injury_report_path.exists() else None

    for candidate in candidate_injury_paths(project_root):
        if candidate.exists():
            return candidate
    return None


def load_injury_report(path: Path) -> pd.DataFrame:
    """Load a user-supplied injury report file from CSV or parquet."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        report = pd.read_csv(path)
    elif suffix == ".parquet":
        report = pd.read_parquet(path)
    else:
        raise ValueError(
            f"Unsupported injury report format for {path}. Use CSV or parquet."
        )

    report.columns = [column.strip() for column in report.columns]
    return report


def _normalize_status(series: pd.Series) -> pd.Series:
    normalized = (
        series.astype("string")
        .str.strip()
        .str.lower()
        .replace({"day-to-day": "questionable"})
    )
    return normalized.fillna("unknown")


def _ensure_required_columns(report: pd.DataFrame) -> None:
    required_columns = {"game_date", "player_name", "status"}
    missing = sorted(required_columns - set(report.columns))
    if missing:
        raise ValueError(
            f"Injury report is missing required columns: {missing}. "
            "Expected at least game_date, player_name, and status."
        )

    if "team_id" not in report.columns and "team_abbreviation" not in report.columns:
        raise ValueError(
            "Injury report must include either team_id or team_abbreviation so rows "
            "can be joined to team-game records."
        )


def _prepare_injury_report(report: pd.DataFrame) -> pd.DataFrame:
    prepared = report.copy()
    _ensure_required_columns(prepared)

    prepared["game_date"] = pd.to_datetime(prepared["game_date"], errors="coerce")
    prepared = prepared[prepared["game_date"].notna()].copy()

    prepared["status_normalized"] = _normalize_status(prepared["status"])
    prepared["status_impact"] = prepared["status_normalized"].map(STATUS_IMPACT_MAP).fillna(0.0)
    usage_weight = prepared["usage_weight"] if "usage_weight" in prepared.columns else pd.Series(
        1.0,
        index=prepared.index,
        dtype="float64",
    )
    minutes_weight = prepared["minutes_weight"] if "minutes_weight" in prepared.columns else pd.Series(
        1.0,
        index=prepared.index,
        dtype="float64",
    )
    prepared["usage_weight"] = pd.to_numeric(usage_weight, errors="coerce").fillna(1.0)
    prepared["minutes_weight"] = pd.to_numeric(minutes_weight, errors="coerce").fillna(1.0)
    prepared["weighted_missing_usage"] = (
        prepared["usage_weight"] * prepared["status_impact"]
    )
    prepared["weighted_missing_minutes"] = (
        prepared["minutes_weight"] * prepared["status_impact"]
    )

    if "team_id" in prepared.columns:
        prepared["team_id"] = pd.to_numeric(prepared["team_id"], errors="coerce").astype("Int64")
    if "team_abbreviation" in prepared.columns:
        prepared["team_abbreviation"] = (
            prepared["team_abbreviation"].astype("string").str.upper().str.strip()
        )

    return prepared


def _aggregate_injury_report(
    prepared: pd.DataFrame,
    join_keys: Iterable[str],
) -> pd.DataFrame:
    def _status_count(statuses: pd.Series, allowed_statuses: set[str]) -> int:
        return int(statuses.isin(allowed_statuses).sum())

    key_columns = ["game_date", *join_keys]
    aggregated = (
        prepared.groupby(key_columns, dropna=False)
        .agg(
            unavailable_player_count=("status_impact", lambda s: int((s > 0).sum())),
            questionable_player_count=(
                "status_normalized",
                lambda s: _status_count(s, QUESTIONABLE_STATUSES),
            ),
            doubtful_player_count=(
                "status_normalized",
                lambda s: _status_count(s, DOUBTFUL_STATUSES),
            ),
            out_player_count=(
                "status_normalized",
                lambda s: _status_count(s, OUT_STATUSES),
            ),
            missing_usage_weight=("weighted_missing_usage", "sum"),
            missing_minutes_weight=("weighted_missing_minutes", "sum"),
        )
        .reset_index()
    )

    aggregated["adjusted_active_roster_size"] = (
        DEFAULT_ACTIVE_ROSTER_SIZE
        - aggregated["out_player_count"]
        - (0.5 * aggregated["doubtful_player_count"])
        - (0.25 * aggregated["questionable_player_count"])
    ).clip(lower=0.0)
    denominator = aggregated["adjusted_active_roster_size"].replace(0.0, 1.0)
    aggregated["redistributed_usage_factor"] = (
        1.0 + (aggregated["missing_usage_weight"] / denominator)
    )
    aggregated["injury_report_available"] = 1
    return aggregated


def add_injury_features(
    team_games: pd.DataFrame,
    project_root: Path,
    injury_report_path: Path | None = None,
) -> tuple[pd.DataFrame, list[str], str]:
    """
    Add programmable injury-report features.

    This function does not fetch an injury feed from the network. It only consumes
    an optional user-supplied CSV/parquet report and otherwise falls back to neutral
    defaults so the pipeline remains runnable without external injury data.
    """
    resolved_path = resolve_injury_report_path(
        project_root=project_root,
        injury_report_path=injury_report_path,
    )
    enriched = team_games.copy()

    if resolved_path is None:
        for column in INJURY_FEATURE_COLUMNS:
            enriched[column] = 0.0
        enriched["adjusted_active_roster_size"] = DEFAULT_ACTIVE_ROSTER_SIZE
        enriched["redistributed_usage_factor"] = 1.0
        enriched["injury_report_available"] = 0
        message = (
            "No injury report file found. Using neutral fallback injury features "
            "(availability flag = 0, burden features = 0, active roster size = 13)."
        )
        return enriched, INJURY_FEATURE_COLUMNS, message

    prepared = _prepare_injury_report(load_injury_report(resolved_path))
    join_key = "team_id" if "team_id" in prepared.columns and prepared["team_id"].notna().any() else "team_abbreviation"
    aggregated = _aggregate_injury_report(prepared, join_keys=[join_key])

    if join_key == "team_abbreviation":
        enriched["team_abbreviation"] = (
            enriched["team_abbreviation"].astype("string").str.upper().str.strip()
        )

    enriched = enriched.merge(
        aggregated,
        on=["game_date", join_key],
        how="left",
    )

    for column in INJURY_FEATURE_COLUMNS:
        if column not in enriched.columns:
            enriched[column] = 0.0

    zero_fill_columns = [
        "injury_report_available",
        "unavailable_player_count",
        "questionable_player_count",
        "doubtful_player_count",
        "out_player_count",
        "missing_usage_weight",
        "missing_minutes_weight",
    ]
    for column in zero_fill_columns:
        enriched[column] = pd.to_numeric(enriched[column], errors="coerce").fillna(0.0)

    enriched["adjusted_active_roster_size"] = pd.to_numeric(
        enriched["adjusted_active_roster_size"],
        errors="coerce",
    ).fillna(DEFAULT_ACTIVE_ROSTER_SIZE)
    enriched["redistributed_usage_factor"] = pd.to_numeric(
        enriched["redistributed_usage_factor"],
        errors="coerce",
    ).fillna(1.0)

    message = (
        f"Loaded injury report from {resolved_path} and joined on {join_key}. "
        "Missing team-game matches were filled with neutral injury values."
    )
    return enriched, INJURY_FEATURE_COLUMNS, message
