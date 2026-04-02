from __future__ import annotations

import argparse
import asyncio
import os
from datetime import datetime, time
from pathlib import Path

import pandas as pd
from aiohttp import ClientSession

if __package__ in (None, ""):
    from utils import PROCESSED_DIR
else:
    from .utils import PROCESSED_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "external" / "injury_reports.csv"
HISTORICAL_INPUT = PROCESSED_DIR / "historical_team_games_clean.parquet"
NBAINJURIES_MIN_SEASON = 2021
DEFAULT_SNAPSHOT_TIME = "17:00"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch NBA injury-report snapshots via nbainjuries and normalize them into "
            "the injury-report schema consumed by build_week2_features.py."
        )
    )
    parser.add_argument(
        "--from-season",
        type=int,
        default=NBAINJURIES_MIN_SEASON,
        help="First season_start year to include. nbainjuries historical coverage begins in 2021.",
    )
    parser.add_argument(
        "--to-season",
        type=int,
        default=None,
        help="Last season_start year to include. Defaults to the max season in the processed data.",
    )
    parser.add_argument(
        "--snapshot-time",
        type=str,
        default=DEFAULT_SNAPSHOT_TIME,
        help="Eastern snapshot time in HH:MM 24-hour format. Default is 17:00.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Maximum number of report fetches to run concurrently.",
    )
    parser.add_argument(
        "--date-from",
        type=str,
        default=None,
        help="Optional inclusive lower bound game date in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--date-to",
        type=str,
        default=None,
        help="Optional inclusive upper bound game date in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="CSV or parquet path for the normalized injury report output.",
    )
    return parser.parse_args()


def parse_snapshot_time(raw_value: str) -> time:
    try:
        return datetime.strptime(raw_value, "%H:%M").time()
    except ValueError as exc:
        raise ValueError(
            f"Invalid --snapshot-time value {raw_value!r}. Expected HH:MM in 24-hour format."
        ) from exc


def ensure_java_home() -> None:
    if os.environ.get("JAVA_HOME"):
        return

    candidate_homes = [
        Path(r"C:\Program Files\Eclipse Adoptium\jdk-25.0.1.8-hotspot"),
        Path(r"C:\Program Files\Java\jdk-21"),
        Path(r"C:\Program Files\Java\jdk-18.0.1"),
    ]
    for candidate in candidate_homes:
        if (candidate / "bin" / "server" / "jvm.dll").exists():
            os.environ["JAVA_HOME"] = str(candidate)
            return


def load_team_name_mapping(df: pd.DataFrame) -> dict[str, str]:
    modern_rows = (
        df.loc[df["season_start"] >= NBAINJURIES_MIN_SEASON, ["team_name", "team_abbreviation"]]
        .dropna()
        .drop_duplicates()
    )
    mapping = {
        str(team_name).strip(): str(team_abbreviation).strip().upper()
        for team_name, team_abbreviation in modern_rows.itertuples(index=False, name=None)
    }
    mapping["Los Angeles Clippers"] = "LAC"
    return mapping


def build_fetch_timestamps(
    df: pd.DataFrame,
    from_season: int,
    to_season: int,
    snapshot_time: time,
    date_from: str | None = None,
    date_to: str | None = None,
) -> list[datetime]:
    filtered = df[
        (df["season_start"] >= from_season)
        & (df["season_start"] <= to_season)
        & df["game_date"].notna()
    ].copy()
    filtered["game_date"] = pd.to_datetime(filtered["game_date"], errors="coerce").dt.normalize()
    if date_from is not None:
        filtered = filtered[filtered["game_date"] >= pd.Timestamp(date_from)]
    if date_to is not None:
        filtered = filtered[filtered["game_date"] <= pd.Timestamp(date_to)]
    unique_dates = (
        filtered["game_date"]
        .dropna()
        .drop_duplicates()
        .sort_values()
        .tolist()
    )
    return [
        datetime.combine(game_date.to_pydatetime().date(), snapshot_time)
        for game_date in unique_dates
    ]


async def fetch_report_frame(timestamp: datetime, session: ClientSession) -> pd.DataFrame:
    from nbainjuries import injury_asy

    frame = await injury_asy.get_reportdata(timestamp, session=session, return_df=True)
    if frame.empty:
        return frame
    enriched = frame.copy()
    enriched["source_timestamp"] = timestamp.strftime("%Y-%m-%d %H:%M")
    enriched["source_provider"] = "nbainjuries"
    return enriched


async def fetch_all_reports(
    timestamps: list[datetime],
    concurrency: int,
) -> tuple[list[pd.DataFrame], list[str]]:
    semaphore = asyncio.Semaphore(concurrency)
    frames: list[pd.DataFrame] = []
    errors: list[str] = []

    async with ClientSession() as session:
        async def _fetch_one(timestamp: datetime) -> None:
            async with semaphore:
                try:
                    frame = await fetch_report_frame(timestamp, session=session)
                    if not frame.empty:
                        frames.append(frame)
                        print(
                            f"Fetched injury report snapshot for {timestamp:%Y-%m-%d %H:%M}: "
                            f"{len(frame)} rows."
                        )
                    else:
                        print(
                            f"Fetched injury report snapshot for {timestamp:%Y-%m-%d %H:%M}: 0 rows."
                        )
                except Exception as exc:
                    message = f"{timestamp:%Y-%m-%d %H:%M} -> {exc}"
                    errors.append(message)
                    print(f"Failed to fetch injury report snapshot for {message}")

        await asyncio.gather(*(_fetch_one(timestamp) for timestamp in timestamps))

    frames.sort(
        key=lambda frame: frame["source_timestamp"].iloc[0] if not frame.empty else ""
    )
    errors.sort()
    return frames, errors


def normalize_nbainjuries_output(
    raw_reports: pd.DataFrame,
    team_name_to_abbreviation: dict[str, str],
) -> pd.DataFrame:
    normalized = raw_reports.copy()
    normalized["game_date"] = pd.to_datetime(normalized["Game Date"], format="%m/%d/%Y", errors="coerce")
    normalized["team"] = normalized["Team"].astype("string").str.strip()
    normalized["player_name"] = normalized["Player Name"].astype("string").str.strip()
    normalized["status"] = normalized["Current Status"].astype("string").str.strip().str.lower()
    normalized["team_abbreviation"] = normalized["team"].map(team_name_to_abbreviation)
    normalized["reason"] = normalized["Reason"].astype("string")
    normalized["matchup"] = normalized["Matchup"].astype("string")
    normalized["game_time"] = normalized["Game Time"].astype("string")

    missing_team_names = sorted(
        normalized.loc[normalized["team_abbreviation"].isna(), "team"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )
    if missing_team_names:
        raise ValueError(
            "Unable to map these nbainjuries team names to team abbreviations: "
            f"{missing_team_names}"
        )

    columns = [
        "game_date",
        "team_abbreviation",
        "player_name",
        "status",
        "reason",
        "matchup",
        "game_time",
        "source_timestamp",
        "source_provider",
    ]
    normalized = normalized[columns].drop_duplicates().sort_values(
        by=["game_date", "team_abbreviation", "player_name", "source_timestamp"],
        kind="stable",
    )
    normalized["game_date"] = normalized["game_date"].dt.strftime("%Y-%m-%d")
    return normalized.reset_index(drop=True)


def save_report(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    if suffix == ".csv":
        df.to_csv(output_path, index=False)
    elif suffix == ".parquet":
        df.to_parquet(output_path, index=False)
    else:
        raise ValueError(f"Unsupported output path {output_path}. Use .csv or .parquet.")


def main() -> None:
    args = parse_args()
    if args.concurrency <= 0:
        raise ValueError("--concurrency must be a positive integer.")

    snapshot_time = parse_snapshot_time(args.snapshot_time)
    ensure_java_home()

    try:
        from nbainjuries import injury as _injury  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "Unable to import nbainjuries. Ensure the package is installed and JAVA_HOME "
            "points to a Java installation with jvm.dll."
        ) from exc

    if not HISTORICAL_INPUT.exists():
        raise FileNotFoundError(f"Missing required input parquet: {HISTORICAL_INPUT}")

    historical = pd.read_parquet(HISTORICAL_INPUT, columns=["season_start", "game_date", "team_name", "team_abbreviation"])
    max_available_season = int(historical["season_start"].dropna().max())
    to_season = max_available_season if args.to_season is None else args.to_season

    if args.from_season < NBAINJURIES_MIN_SEASON:
        raise ValueError(
            f"nbainjuries historical coverage begins with season_start={NBAINJURIES_MIN_SEASON}."
        )
    if to_season < args.from_season:
        raise ValueError("--to-season must be greater than or equal to --from-season.")

    team_name_mapping = load_team_name_mapping(historical)
    timestamps = build_fetch_timestamps(
        historical,
        from_season=args.from_season,
        to_season=to_season,
        snapshot_time=snapshot_time,
        date_from=args.date_from,
        date_to=args.date_to,
    )
    print(
        f"Preparing to fetch {len(timestamps)} injury report snapshots for seasons "
        f"{args.from_season} to {to_season} at {args.snapshot_time} ET."
    )

    raw_frames, errors = asyncio.run(fetch_all_reports(timestamps, concurrency=args.concurrency))
    if not raw_frames:
        raise RuntimeError(
            "No injury report snapshots were retrieved. Check your network access, "
            "snapshot time, or selected season range."
        )

    combined = pd.concat(raw_frames, ignore_index=True)
    normalized = normalize_nbainjuries_output(combined, team_name_mapping)
    save_report(normalized, args.output)

    print(f"Saved normalized injury report: shape={normalized.shape} -> {args.output}")
    if errors:
        print(f"Encountered {len(errors)} fetch failures. First 10 errors:")
        for message in errors[:10]:
            print(f"  {message}")


if __name__ == "__main__":
    main()
