from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_SEASON_DIR = RAW_DIR / "team_game_logs_by_season"
PROCESSED_DIR = DATA_DIR / "processed"
FAILED_SEASONS_LOG = RAW_DIR / "failed_seasons.txt"

SEASON_START_YEAR = 1946
SEASON_END_YEAR = 2024
REGULAR_SEASON = "Regular Season"
LEAGUE_ID = "00"


def ensure_data_directories() -> None:
    """Create the expected project data directories if they are missing."""
    RAW_SEASON_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def season_string(start_year: int) -> str:
    """Convert a season start year like 2010 into a season label like 2010-11."""
    end_year_suffix = str((start_year + 1) % 100).zfill(2)
    return f"{start_year}-{end_year_suffix}"


def iter_season_strings(
    start_year: int = SEASON_START_YEAR,
    end_year: int = SEASON_END_YEAR,
) -> Iterator[str]:
    """Yield season labels from start_year through end_year inclusive."""
    for year in range(start_year, end_year + 1):
        yield season_string(year)


def parse_season_start(season_value: object) -> int | None:
    """Extract the first year from a season value such as '2010-11'."""
    if pd.isna(season_value):
        return None

    season_text = str(season_value).strip()
    if not season_text:
        return None

    head = season_text[:4]
    if head.isdigit():
        return int(head)

    return None


def first_non_null_column(df: pd.DataFrame, candidates: Iterable[str]) -> pd.Series:
    """Return the first available candidate column, or an all-null series."""
    for column in candidates:
        if column in df.columns:
            return df[column]
    return pd.Series([pd.NA] * len(df), index=df.index)
