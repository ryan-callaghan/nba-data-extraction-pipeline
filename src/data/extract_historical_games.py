from __future__ import annotations

import random
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
import sys
from typing import Callable

import pandas as pd
import requests
from nba_api.stats.endpoints import LeagueGameFinder, TeamGameLogs
from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parent))
    from utils import (
        FAILED_SEASONS_LOG,
        LEAGUE_ID,
        RAW_SEASON_DIR,
        REGULAR_SEASON,
        ensure_data_directories,
        iter_season_strings,
        parse_season_start,
    )
else:
    from .utils import (
        FAILED_SEASONS_LOG,
        LEAGUE_ID,
        RAW_SEASON_DIR,
        REGULAR_SEASON,
        ensure_data_directories,
        iter_season_strings,
        parse_season_start,
    )

DEFAULT_TIMEOUT = 30
MAX_RETRIES = 5
BACKOFF_BASE_SECONDS = 1.5
BACKOFF_CAP_SECONDS = 60.0
SUCCESS_SLEEP_RANGE = (0.8, 2.2)
DATE_WINDOW_DAYS = 45


@dataclass(frozen=True)
class RetryConfig:
    max_retries: int = MAX_RETRIES
    backoff_base_seconds: float = BACKOFF_BASE_SECONDS
    backoff_cap_seconds: float = BACKOFF_CAP_SECONDS
    success_sleep_min_seconds: float = SUCCESS_SLEEP_RANGE[0]
    success_sleep_max_seconds: float = SUCCESS_SLEEP_RANGE[1]
    timeout_seconds: int = DEFAULT_TIMEOUT


def append_failure_log(season: str, error: str) -> None:
    FAILED_SEASONS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with FAILED_SEASONS_LOG.open("a", encoding="utf-8") as handle:
        handle.write(f"{season}\t{error}\n")


def polite_sleep(config: RetryConfig) -> None:
    delay = random.uniform(
        config.success_sleep_min_seconds,
        config.success_sleep_max_seconds,
    )
    time.sleep(delay)


def retry_with_backoff(
    request_name: str,
    request_func: Callable[[], pd.DataFrame],
    config: RetryConfig,
) -> pd.DataFrame:
    """
    Execute one nba_api request with retries.

    The project brief mentions cursor-based pagination, but nba_api does not expose
    a documented cursor for these historical stats endpoints. This pipeline therefore
    uses batching instead: season-by-season requests by default, with date-window
    batching as a fallback for troublesome seasons.
    """

    last_error: Exception | None = None

    for attempt in range(1, config.max_retries + 1):
        try:
            frame = request_func()
            polite_sleep(config)
            return frame
        except (
            requests.exceptions.RequestException,
            requests.exceptions.Timeout,
            ValueError,
            Exception,
        ) as exc:
            last_error = exc
            if attempt == config.max_retries:
                break

            sleep_seconds = min(
                config.backoff_cap_seconds,
                config.backoff_base_seconds * (2 ** (attempt - 1)),
            )
            sleep_seconds += random.uniform(0.1, 0.9)
            print(
                f"[retry] {request_name} failed on attempt {attempt}/{config.max_retries}: "
                f"{exc}. Sleeping {sleep_seconds:.2f}s before retry."
            )
            time.sleep(sleep_seconds)

    raise RuntimeError(
        f"{request_name} failed after {config.max_retries} attempts: {last_error}"
    ) from last_error


def season_bounds(season: str) -> tuple[date, date]:
    start_year = parse_season_start(season)
    if start_year is None:
        raise ValueError(f"Could not parse season start year from {season!r}")

    # Covers the typical NBA regular-season window while remaining wide enough for
    # lockouts, schedule shifts, and historical variations.
    return date(start_year, 10, 1), date(start_year + 1, 6, 30)


def build_date_windows(season: str, window_days: int = DATE_WINDOW_DAYS) -> list[tuple[str, str]]:
    season_start, season_end = season_bounds(season)
    windows: list[tuple[str, str]] = []
    current = season_start

    while current <= season_end:
        window_end = min(current + timedelta(days=window_days - 1), season_end)
        windows.append((current.isoformat(), window_end.isoformat()))
        current = window_end + timedelta(days=1)

    return windows


def fetch_team_game_logs(season: str, config: RetryConfig) -> pd.DataFrame:
    def _request() -> pd.DataFrame:
        endpoint = TeamGameLogs(
            season_nullable=season,
            season_type_nullable=REGULAR_SEASON,
            league_id_nullable=LEAGUE_ID,
            timeout=config.timeout_seconds,
        )
        return endpoint.get_data_frames()[0]

    frame = retry_with_backoff(
        request_name=f"TeamGameLogs season={season}",
        request_func=_request,
        config=config,
    )
    frame["source_endpoint"] = "TeamGameLogs"
    return frame


def fetch_league_game_finder_season(season: str, config: RetryConfig) -> pd.DataFrame:
    def _request() -> pd.DataFrame:
        endpoint = LeagueGameFinder(
            player_or_team_abbreviation="T",
            season_nullable=season,
            season_type_nullable=REGULAR_SEASON,
            league_id_nullable=LEAGUE_ID,
            timeout=config.timeout_seconds,
        )
        return endpoint.get_data_frames()[0]

    frame = retry_with_backoff(
        request_name=f"LeagueGameFinder season={season}",
        request_func=_request,
        config=config,
    )
    frame["source_endpoint"] = "LeagueGameFinderSeason"
    return frame


def fetch_league_game_finder_by_windows(season: str, config: RetryConfig) -> pd.DataFrame:
    """
    Fallback batching within a season.

    This is the honest replacement for undocumented cursor pagination: split one
    season into smaller date windows and fetch each window serially.
    """

    frames: list[pd.DataFrame] = []
    windows = build_date_windows(season)
    print(f"[fallback] Using date-window batching for {season} across {len(windows)} windows.")

    for date_from, date_to in windows:
        def _request() -> pd.DataFrame:
            endpoint = LeagueGameFinder(
                player_or_team_abbreviation="T",
                season_nullable=season,
                season_type_nullable=REGULAR_SEASON,
                league_id_nullable=LEAGUE_ID,
                date_from_nullable=date_from,
                date_to_nullable=date_to,
                timeout=config.timeout_seconds,
            )
            return endpoint.get_data_frames()[0]

        window_frame = retry_with_backoff(
            request_name=(
                f"LeagueGameFinder season={season} date_from={date_from} date_to={date_to}"
            ),
            request_func=_request,
            config=config,
        )

        if not window_frame.empty:
            window_frame["source_endpoint"] = "LeagueGameFinderWindow"
            window_frame["source_date_from"] = date_from
            window_frame["source_date_to"] = date_to
            frames.append(window_frame)

    if not frames:
        return pd.DataFrame()

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates().reset_index(drop=True)
    return merged


def is_usable_frame(frame: pd.DataFrame) -> bool:
    if frame.empty:
        return False

    normalized_columns = {column.upper() for column in frame.columns}
    required_candidates = {"GAME_ID", "TEAM_ID", "GAME_DATE"}
    return required_candidates.issubset(normalized_columns)


def fetch_one_season(season: str, config: RetryConfig) -> pd.DataFrame:
    """
    Fetch one season of historical regular-season team game logs.

    The pipeline is intentionally batch-based rather than cursor-based. nba_api stats
    endpoints do not expose a documented cursor for this use case, so the extractor
    pages through history by season and only falls back to date-window batches when a
    full-season request is unreliable or unusable.
    """

    primary_error: Exception | None = None

    try:
        primary_frame = fetch_team_game_logs(season=season, config=config)
        if is_usable_frame(primary_frame):
            return primary_frame
        raise RuntimeError(
            f"TeamGameLogs returned unusable results for {season}: shape={primary_frame.shape}"
        )
    except Exception as exc:
        primary_error = exc
        print(f"[fallback] Primary TeamGameLogs failed for {season}: {exc}")

    try:
        season_frame = fetch_league_game_finder_season(season=season, config=config)
        if is_usable_frame(season_frame):
            return season_frame
        raise RuntimeError(
            f"LeagueGameFinder season request returned unusable results for {season}: "
            f"shape={season_frame.shape}"
        )
    except Exception as exc:
        print(f"[fallback] Full-season LeagueGameFinder failed for {season}: {exc}")

    try:
        window_frame = fetch_league_game_finder_by_windows(season=season, config=config)
        if is_usable_frame(window_frame):
            return window_frame
        raise RuntimeError(
            f"LeagueGameFinder date windows returned unusable results for {season}: "
            f"shape={window_frame.shape}"
        )
    except Exception as exc:
        raise RuntimeError(
            f"All extraction strategies failed for {season}. "
            f"Primary error: {primary_error}. Final fallback error: {exc}"
        ) from exc


def season_output_path(season: str) -> Path:
    return RAW_SEASON_DIR / f"{season}.csv"


def main() -> None:
    ensure_data_directories()
    config = RetryConfig()
    seasons = list(iter_season_strings())

    print(
        f"Starting historical extraction for {len(seasons)} seasons "
        f"from {seasons[0]} through {seasons[-1]}."
    )
    print(
        "Batching strategy: season-by-season requests by default, with optional "
        "date-window batching fallback inside a season. No undocumented cursor "
        "parameters are used."
    )

    for season in tqdm(seasons, desc="Extracting seasons", unit="season"):
        output_path = season_output_path(season)
        if output_path.exists():
            print(f"[skip] {season} already exists at {output_path}.")
            continue

        try:
            frame = fetch_one_season(season=season, config=config)
            frame["source_season_file"] = output_path.name
            frame.to_csv(output_path, index=False)
            print(f"[saved] {season}: {len(frame):,} rows -> {output_path}")
        except Exception as exc:
            error_message = str(exc)
            append_failure_log(season, error_message)
            print(f"[error] {season} failed and was logged to {FAILED_SEASONS_LOG}: {error_message}")


if __name__ == "__main__":
    main()
