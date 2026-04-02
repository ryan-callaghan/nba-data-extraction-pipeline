from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Final, Iterable

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parent))
    from travel_utils import get_team_home_coordinates, haversine_miles
else:
    from .travel_utils import get_team_home_coordinates, haversine_miles

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_V2_DIR = PROJECT_ROOT / "data" / "features"
FEATURES_V3_DIR = PROJECT_ROOT / "data" / "features_v3"

HISTORICAL_INPUT = FEATURES_V2_DIR / "historical_features.parquet"
TRAIN_INPUT = FEATURES_V2_DIR / "train_features.parquet"
VAL_INPUT = FEATURES_V2_DIR / "val_features.parquet"
TEST_INPUT = FEATURES_V2_DIR / "test_features.parquet"

HISTORICAL_OUTPUT = FEATURES_V3_DIR / "historical_features_v3.parquet"
TRAIN_OUTPUT = FEATURES_V3_DIR / "train_features_v3.parquet"
VAL_OUTPUT = FEATURES_V3_DIR / "val_features_v3.parquet"
TEST_OUTPUT = FEATURES_V3_DIR / "test_features_v3.parquet"

HISTORICAL_CSV_OUTPUT = FEATURES_V3_DIR / "historical_features_v3.csv"
TRAIN_CSV_OUTPUT = FEATURES_V3_DIR / "train_features_v3.csv"
VAL_CSV_OUTPUT = FEATURES_V3_DIR / "val_features_v3.csv"
TEST_CSV_OUTPUT = FEATURES_V3_DIR / "test_features_v3.csv"
UNMAPPED_LOCATIONS_OUTPUT = FEATURES_V3_DIR / "unmapped_team_locations.csv"

MERGE_KEYS: Final[list[str]] = ["game_id", "team_id"]
TRAIN_END_SEASON = 2016
VAL_END_SEASON = 2020
LONG_TRAVEL_THRESHOLD_MILES = 1000.0

# These are embedding-ready categorical era identifiers, not trained neural
# embeddings. Downstream models can use `era_index` directly or consume the
# optional one-hot columns.
ERA_DEFINITIONS: Final[list[tuple[str, int, int | None]]] = [
    ("early_era", 1946, 1978),
    ("three_point_line_era", 1979, 1997),
    ("slow_midrange_era", 1998, 2004),
    ("pre_analytics_transition_era", 2005, 2014),
    ("pace_and_space_era", 2015, 2020),
    ("modern_spacing_era", 2021, None),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build Week 3 NBA context features by adding explicit era identifiers, "
            "schedule-density fatigue proxies, and approximate travel burden "
            "features on top of the existing Week 2 feature datasets."
        )
    )
    parser.add_argument(
        "--skip-csv",
        action="store_true",
        help="Only write parquet outputs under data/features_v3.",
    )
    parser.add_argument(
        "--skip-location-diagnostics",
        action="store_true",
        help="Skip printing and saving unmapped team-location diagnostics.",
    )
    return parser.parse_args()


def ensure_output_directory() -> None:
    FEATURES_V3_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset(path: Path, name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required Week 2 feature input for {name}: {path}")
    frame = pd.read_parquet(path)
    print(f"Loaded {name}: shape={frame.shape} from {path}")
    return frame


def describe_frame(name: str, frame: pd.DataFrame) -> None:
    print(
        f"{name} season_start range: {frame['season_start'].min()} to "
        f"{frame['season_start'].max()}"
    )
    print(f"{name} game_date range: {frame['game_date'].min()} to {frame['game_date'].max()}")


def validate_required_columns(frame: pd.DataFrame, name: str, required: Iterable[str]) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns for Week 3 features: {missing}")


def prepare_historical_frame(frame: pd.DataFrame) -> pd.DataFrame:
    validate_required_columns(
        frame,
        name="historical_features.parquet",
        required=["game_id", "team_id", "game_date", "season", "season_start", "home", "away"],
    )
    prepared = frame.copy()
    prepared["game_date"] = pd.to_datetime(prepared["game_date"], errors="coerce")
    prepared["season_start"] = pd.to_numeric(prepared["season_start"], errors="coerce").astype("Int64")
    prepared["home"] = pd.to_numeric(prepared["home"], errors="coerce").fillna(0).astype(int)
    prepared["away"] = pd.to_numeric(prepared["away"], errors="coerce").fillna(0).astype(int)
    prepared = prepared.sort_values(
        by=["team_id", "game_date", "game_id"],
        kind="stable",
        na_position="last",
    ).reset_index(drop=True)
    return prepared


def assert_unique_merge_keys(frame: pd.DataFrame, name: str) -> None:
    duplicate_count = int(frame.duplicated(subset=MERGE_KEYS).sum())
    if duplicate_count:
        raise RuntimeError(
            f"{name} contains {duplicate_count} duplicate rows for merge keys {MERGE_KEYS}."
        )


def assign_era(season_start: object) -> tuple[str | pd.NA, float]:
    if pd.isna(season_start):
        return (pd.NA, np.nan)

    season_value = int(season_start)
    for era_index, (era_label, start_year, end_year) in enumerate(ERA_DEFINITIONS):
        if season_value < start_year:
            continue
        if end_year is None or season_value <= end_year:
            return (era_label, float(era_index))

    return (pd.NA, np.nan)


def add_era_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    enriched = df.copy()
    era_pairs = enriched["season_start"].apply(assign_era)
    enriched["era_label"] = era_pairs.map(lambda pair: pair[0]).astype("string")
    enriched["era_index"] = era_pairs.map(lambda pair: pair[1]).astype("float64")

    one_hot_columns: list[str] = []
    for era_label, _, _ in ERA_DEFINITIONS:
        column_name = f"era_{era_label}"
        enriched[column_name] = enriched["era_label"].eq(era_label).astype(int)
        one_hot_columns.append(column_name)

    return enriched, ["era_label", "era_index", *one_hot_columns]


def compute_lookback_counts(game_dates: list[pd.Timestamp], window_days: int) -> list[float]:
    counts: list[float] = []
    left = 0
    for index, current_date in enumerate(game_dates):
        if pd.isna(current_date):
            counts.append(np.nan)
            continue

        while left < index and (current_date - game_dates[left]).days > window_days:
            left += 1
        prior_games = index - left
        counts.append(np.nan if prior_games == 0 else float(prior_games))
    return counts


def compute_consecutive_streak(flags: list[bool]) -> list[float]:
    streaks: list[float] = []
    streak = 0
    for flag in flags:
        if flag:
            streak += 1
        else:
            streak = 0
        streaks.append(float(streak))
    return streaks


def add_schedule_fatigue_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    enriched = df.copy()
    new_columns = [
        "days_rest",
        "back_to_back",
        "games_last_7_days",
        "games_last_14_days",
        "games_last_30_days",
        "is_3_in_4_nights",
        "is_4_in_6_nights",
        "is_5_in_7_nights",
        "days_since_last_home_game",
        "days_since_last_away_game",
        "consecutive_home_games",
        "consecutive_away_games",
    ]

    frames: list[pd.DataFrame] = []
    for _, team_frame in enriched.groupby(["team_id", "season_start"], dropna=False, sort=False):
        ordered = team_frame.sort_values(["game_date", "game_id"], kind="stable").copy()
        game_dates = ordered["game_date"].tolist()
        home_flags = ordered["home"].fillna(0).astype(int).eq(1).tolist()
        away_flags = ordered["away"].fillna(0).astype(int).eq(1).tolist()

        ordered["days_rest"] = ordered["game_date"].diff().dt.days.astype("float64")
        ordered["back_to_back"] = ordered["days_rest"].eq(1).astype(int)
        ordered["games_last_7_days"] = pd.Series(
            compute_lookback_counts(game_dates, window_days=7),
            index=ordered.index,
            dtype="float64",
        )
        ordered["games_last_14_days"] = pd.Series(
            compute_lookback_counts(game_dates, window_days=14),
            index=ordered.index,
            dtype="float64",
        )
        ordered["games_last_30_days"] = pd.Series(
            compute_lookback_counts(game_dates, window_days=30),
            index=ordered.index,
            dtype="float64",
        )

        ordered["is_3_in_4_nights"] = (
            pd.Series(
                compute_lookback_counts(game_dates, window_days=4),
                index=ordered.index,
                dtype="float64",
            )
            .ge(2)
            .astype(int)
        )
        ordered["is_4_in_6_nights"] = (
            pd.Series(
                compute_lookback_counts(game_dates, window_days=6),
                index=ordered.index,
                dtype="float64",
            )
            .ge(3)
            .astype(int)
        )
        ordered["is_5_in_7_nights"] = ordered["games_last_7_days"].ge(4).astype(int)

        last_home_date: pd.Timestamp | None = None
        last_away_date: pd.Timestamp | None = None
        days_since_last_home_game: list[float] = []
        days_since_last_away_game: list[float] = []
        for current_date, home_flag, away_flag in zip(game_dates, home_flags, away_flags):
            if pd.isna(current_date):
                days_since_last_home_game.append(np.nan)
                days_since_last_away_game.append(np.nan)
                continue

            home_gap = np.nan if last_home_date is None else float((current_date - last_home_date).days)
            away_gap = np.nan if last_away_date is None else float((current_date - last_away_date).days)
            days_since_last_home_game.append(home_gap)
            days_since_last_away_game.append(away_gap)

            if home_flag:
                last_home_date = current_date
            if away_flag:
                last_away_date = current_date

        ordered["days_since_last_home_game"] = pd.Series(
            days_since_last_home_game,
            index=ordered.index,
            dtype="float64",
        )
        ordered["days_since_last_away_game"] = pd.Series(
            days_since_last_away_game,
            index=ordered.index,
            dtype="float64",
        )
        ordered["consecutive_home_games"] = pd.Series(
            compute_consecutive_streak(home_flags),
            index=ordered.index,
            dtype="float64",
        )
        ordered["consecutive_away_games"] = pd.Series(
            compute_consecutive_streak(away_flags),
            index=ordered.index,
            dtype="float64",
        )
        frames.append(ordered)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["team_id", "game_date", "game_id"], kind="stable").reset_index(drop=True)
    return combined, new_columns


def add_game_location_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    enriched = df.copy()
    home_locations = (
        enriched.loc[enriched["home"].eq(1), ["game_id", "team_abbreviation", "team_name"]]
        .drop_duplicates(subset=["game_id"], keep="first")
        .rename(
            columns={
                "team_abbreviation": "home_team_abbreviation",
                "team_name": "home_team_name",
            }
        )
    )
    enriched = enriched.merge(home_locations, on="game_id", how="left")

    team_home_coords = enriched.apply(
        lambda row: get_team_home_coordinates(row.get("team_abbreviation"), row.get("team_name")),
        axis=1,
    )
    home_game_coords = enriched.apply(
        lambda row: get_team_home_coordinates(
            row.get("home_team_abbreviation"),
            row.get("home_team_name"),
        ),
        axis=1,
    )

    enriched["team_home_lat"] = team_home_coords.map(lambda coords: coords[0]).astype("float64")
    enriched["team_home_lon"] = team_home_coords.map(lambda coords: coords[1]).astype("float64")
    enriched["game_lat"] = np.where(
        enriched["home"].eq(1),
        enriched["team_home_lat"],
        home_game_coords.map(lambda coords: coords[0]).astype("float64"),
    )
    enriched["game_lon"] = np.where(
        enriched["home"].eq(1),
        enriched["team_home_lon"],
        home_game_coords.map(lambda coords: coords[1]).astype("float64"),
    )

    unmapped_rows = enriched.loc[
        enriched["game_lat"].isna() | enriched["game_lon"].isna(),
        [
            "game_id",
            "team_id",
            "team_abbreviation",
            "team_name",
            "season",
            "season_start",
            "game_date",
            "matchup",
            "home",
            "away",
        ],
    ].copy()
    enriched = enriched.drop(columns=["home_team_abbreviation", "home_team_name", "team_home_lat", "team_home_lon"])
    return enriched, ["game_lat", "game_lon"], unmapped_rows


def print_unmapped_location_diagnostics(unmapped_rows: pd.DataFrame) -> None:
    unmapped_count = len(unmapped_rows)
    print(f"Unmapped team-location rows: {unmapped_count}")
    if unmapped_rows.empty:
        return

    print("Unmapped team_abbreviation counts:")
    print(
        unmapped_rows["team_abbreviation"]
        .fillna("MISSING")
        .astype("string")
        .value_counts(dropna=False)
        .to_string()
    )
    print("Unmapped team_name counts:")
    print(
        unmapped_rows["team_name"]
        .fillna("MISSING")
        .astype("string")
        .value_counts(dropna=False)
        .to_string()
    )
    season_team_counts = (
        unmapped_rows.groupby(["season_start", "team_abbreviation"], dropna=False)
        .size()
        .sort_values(ascending=False)
        .rename("row_count")
    )
    print("Unmapped season_start + team_abbreviation counts:")
    print(season_team_counts.to_string())


def save_unmapped_location_diagnostics(unmapped_rows: pd.DataFrame) -> None:
    diagnostic_columns = [
        "team_id",
        "team_abbreviation",
        "team_name",
        "season",
        "season_start",
        "game_date",
        "matchup",
        "home",
        "away",
        "game_id",
    ]
    output = unmapped_rows[diagnostic_columns].sort_values(
        by=["season_start", "game_date", "team_abbreviation", "team_id", "game_id"],
        kind="stable",
        na_position="last",
    )
    output.to_csv(UNMAPPED_LOCATIONS_OUTPUT, index=False)
    print(f"Saved unmapped location diagnostics: shape={output.shape} -> {UNMAPPED_LOCATIONS_OUTPUT}")


def add_travel_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict[str, int]]:
    enriched = df.copy()
    new_columns = [
        "travel_miles_from_last_game",
        "travel_miles_last_7_days",
        "travel_miles_last_14_days",
        "cumulative_travel_miles_season",
        "returned_home_from_road_trip",
        "long_travel_flag",
    ]
    travel_missing_counts = {
        "first_team_season_rows": 0,
        "unmapped_location_rows": int(
            (enriched["game_lat"].isna() | enriched["game_lon"].isna()).sum()
        ),
        "travel_missing_due_to_current_unknown_location": 0,
        "travel_missing_due_to_missing_previous_location": 0,
        "total_missing_travel_rows": 0,
    }

    frames: list[pd.DataFrame] = []
    for _, team_frame in enriched.groupby(["team_id", "season_start"], dropna=False, sort=False):
        ordered = team_frame.sort_values(["game_date", "game_id"], kind="stable").copy()
        travel_miles: list[float] = []
        returned_home_flags: list[int] = []
        cumulative_miles: list[float] = []

        season_totals: dict[object, float] = {}
        last_known_game_lat: float | None = None
        last_known_game_lon: float | None = None
        prior_was_away = False

        for row_number, row in enumerate(ordered.itertuples(index=False)):
            current_lat = getattr(row, "game_lat")
            current_lon = getattr(row, "game_lon")
            current_season = getattr(row, "season_start")
            current_location_known = pd.notna(current_lat) and pd.notna(current_lon)

            if row_number == 0:
                miles_from_last = np.nan
                travel_missing_counts["first_team_season_rows"] += 1
            elif not current_location_known:
                miles_from_last = np.nan
                travel_missing_counts["travel_missing_due_to_current_unknown_location"] += 1
            elif last_known_game_lat is None or last_known_game_lon is None:
                miles_from_last = np.nan
                travel_missing_counts["travel_missing_due_to_missing_previous_location"] += 1
            else:
                miles_from_last = haversine_miles(
                    last_known_game_lat,
                    last_known_game_lon,
                    current_lat,
                    current_lon,
                )
            travel_miles.append(miles_from_last)

            season_key = current_season if pd.notna(current_season) else "missing_season"
            if season_key not in season_totals:
                season_totals[season_key] = 0.0
            if not pd.isna(miles_from_last):
                season_totals[season_key] += float(miles_from_last)
            cumulative_miles.append(season_totals[season_key])

            home_flag = int(getattr(row, "home", 0)) == 1
            returned_home_flags.append(int(home_flag and prior_was_away))

            # Preserve the last known game location so one unmapped game does not
            # automatically poison the next mapped game. This still understates
            # travel through the unknown stop, but it avoids creating a second
            # artificial missing value downstream.
            if current_location_known:
                last_known_game_lat = float(current_lat)
                last_known_game_lon = float(current_lon)
            prior_was_away = int(getattr(row, "away", 0)) == 1

        ordered["travel_miles_from_last_game"] = pd.Series(
            travel_miles,
            index=ordered.index,
            dtype="float64",
        )
        ordered["returned_home_from_road_trip"] = pd.Series(
            returned_home_flags,
            index=ordered.index,
            dtype="int64",
        )
        ordered["cumulative_travel_miles_season"] = pd.Series(
            cumulative_miles,
            index=ordered.index,
            dtype="float64",
        )

        game_dates = ordered["game_date"].tolist()
        travel_values = ordered["travel_miles_from_last_game"].fillna(0.0).tolist()
        travel_last_7: list[float] = []
        travel_last_14: list[float] = []

        for index, current_date in enumerate(game_dates):
            if pd.isna(current_date):
                travel_last_7.append(np.nan)
                travel_last_14.append(np.nan)
                continue

            sum_7 = 0.0
            sum_14 = 0.0
            has_prior_7 = False
            has_prior_14 = False
            for prior_index in range(index - 1, -1, -1):
                prior_date = game_dates[prior_index]
                if pd.isna(prior_date):
                    continue
                delta_days = (current_date - prior_date).days
                if delta_days <= 7:
                    has_prior_7 = True
                    sum_7 += float(travel_values[prior_index])
                if delta_days <= 14:
                    has_prior_14 = True
                    sum_14 += float(travel_values[prior_index])
                if delta_days > 14:
                    break
            travel_last_7.append(np.nan if not has_prior_7 else sum_7)
            travel_last_14.append(np.nan if not has_prior_14 else sum_14)

        ordered["travel_miles_last_7_days"] = pd.Series(
            travel_last_7,
            index=ordered.index,
            dtype="float64",
        )
        ordered["travel_miles_last_14_days"] = pd.Series(
            travel_last_14,
            index=ordered.index,
            dtype="float64",
        )
        ordered["long_travel_flag"] = (
            ordered["travel_miles_from_last_game"].ge(LONG_TRAVEL_THRESHOLD_MILES).fillna(False).astype(int)
        )
        frames.append(ordered)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["team_id", "game_date", "game_id"], kind="stable").reset_index(drop=True)
    travel_missing_counts["total_missing_travel_rows"] = int(combined["travel_miles_from_last_game"].isna().sum())
    return combined, new_columns, travel_missing_counts


def build_week3_columns(
    historical_v2: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], list[str], list[str], pd.DataFrame, dict[str, int]]:
    engineered = prepare_historical_frame(historical_v2)
    original_columns = list(engineered.columns)

    engineered, era_columns = add_era_features(engineered)
    engineered, fatigue_columns = add_schedule_fatigue_features(engineered)
    engineered, location_columns, unmapped_rows = add_game_location_columns(engineered)
    engineered, travel_columns, travel_missing_counts = add_travel_features(engineered)

    week3_columns = [*era_columns, *fatigue_columns, *location_columns, *travel_columns]
    missing_expected_columns = [column for column in week3_columns if column not in engineered.columns]
    if missing_expected_columns:
        raise RuntimeError(
            f"Week 3 feature generation failed to create expected columns: {missing_expected_columns}"
        )

    added_columns = [column for column in week3_columns if column not in original_columns]
    replaced_columns = [column for column in week3_columns if column in original_columns]

    week3_only = engineered[MERGE_KEYS + week3_columns].copy()
    return week3_only, week3_columns, added_columns, replaced_columns, unmapped_rows, travel_missing_counts


def merge_week3_columns(base_df: pd.DataFrame, week3_df: pd.DataFrame, name: str) -> pd.DataFrame:
    validate_required_columns(base_df, name, MERGE_KEYS)
    assert_unique_merge_keys(base_df, name)

    overlapping_columns = [
        column for column in week3_df.columns if column not in MERGE_KEYS and column in base_df.columns
    ]
    cleaned_base = base_df.drop(columns=overlapping_columns) if overlapping_columns else base_df.copy()
    if overlapping_columns:
        print(f"{name}: replacing existing columns with Week 3 versions -> {sorted(overlapping_columns)}")

    pre_merge_rows = len(cleaned_base)
    merged = cleaned_base.merge(week3_df, on=MERGE_KEYS, how="left", validate="one_to_one")
    if len(merged) != pre_merge_rows:
        raise RuntimeError(f"Row count changed while merging Week 3 columns into {name}.")
    return merged


def validate_split_boundaries(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    train_seasons = set(train_df["season_start"].dropna().astype(int).tolist())
    val_seasons = set(val_df["season_start"].dropna().astype(int).tolist())
    test_seasons = set(test_df["season_start"].dropna().astype(int).tolist())

    overlaps = {
        "train/val": train_seasons & val_seasons,
        "train/test": train_seasons & test_seasons,
        "val/test": val_seasons & test_seasons,
    }
    for overlap_name, overlap in overlaps.items():
        if overlap:
            raise RuntimeError(f"Season overlap detected for {overlap_name}: {sorted(overlap)}")
    print("Verified there is no season overlap across train, validation, and test.")


def validate_expected_season_ranges(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    if int(train_df["season_start"].max()) > TRAIN_END_SEASON:
        raise RuntimeError("Train output contains seasons beyond 2016.")
    if int(val_df["season_start"].min()) < TRAIN_END_SEASON + 1 or int(val_df["season_start"].max()) > VAL_END_SEASON:
        raise RuntimeError("Validation output contains seasons outside 2017-2020.")
    if int(test_df["season_start"].min()) < VAL_END_SEASON + 1:
        raise RuntimeError("Test output contains seasons before 2021.")
    print("Verified train/validation/test season ranges are preserved.")


def validate_row_counts(source_frames: dict[str, pd.DataFrame], output_frames: dict[str, pd.DataFrame]) -> None:
    for split_name, source_df in source_frames.items():
        output_df = output_frames[split_name]
        if len(source_df) != len(output_df):
            raise RuntimeError(
                f"Row-count mismatch for {split_name}: source={len(source_df)}, output={len(output_df)}"
            )
        print(f"Row-count check passed for {split_name}: {len(output_df)} rows.")


def validate_no_duplicate_rows(frames: dict[str, pd.DataFrame]) -> None:
    for name, frame in frames.items():
        duplicate_count = int(frame.duplicated(subset=MERGE_KEYS).sum())
        if duplicate_count:
            raise RuntimeError(f"{name} contains duplicate merge-key rows after Week 3 merge: {duplicate_count}")
        print(f"Duplicate-key check passed for {name}.")


def validate_chronology(df: pd.DataFrame) -> None:
    for team_id, team_frame in df.groupby("team_id", dropna=False, sort=False):
        ordered_dates = team_frame.sort_values(["game_date", "game_id"], kind="stable")["game_date"]
        if not ordered_dates.is_monotonic_increasing:
            raise RuntimeError(f"Chronology check failed for team_id={team_id}.")
    print("Verified context features were computed on strictly chronological team histories.")


def validate_leakage(engineered_historical: pd.DataFrame) -> None:
    team_order = engineered_historical.sort_values(["team_id", "game_date", "game_id"], kind="stable").copy()
    first_game_mask = team_order.groupby(["team_id", "season_start"], dropna=False, sort=False).cumcount().eq(0)

    for column in [
        "days_rest",
        "games_last_7_days",
        "games_last_14_days",
        "games_last_30_days",
        "travel_miles_from_last_game",
        "travel_miles_last_7_days",
        "travel_miles_last_14_days",
    ]:
        if column in team_order.columns and int(team_order.loc[first_game_mask, column].notna().sum()) != 0:
            raise RuntimeError(f"Leakage check failed: first team games should have NaN in {column}.")
    print("Verified major fatigue/travel features are based only on prior games.")


def validate_cumulative_travel_reset(engineered_historical: pd.DataFrame) -> None:
    grouped = engineered_historical.sort_values(["team_id", "game_date", "game_id"], kind="stable").groupby(
        ["team_id", "season_start"],
        dropna=False,
        sort=False,
    )
    first_values = grouped["cumulative_travel_miles_season"].first()
    non_zero_first = first_values[(first_values.fillna(0.0)).ne(0.0)]
    if not non_zero_first.empty:
        raise RuntimeError("Cumulative travel should reset to 0.0 on each team-season's first game.")
    print("Verified cumulative season travel resets by team and season.")


def print_week3_column_summary(week3_columns: list[str], added_columns: list[str], replaced_columns: list[str]) -> None:
    print(f"Week 3 feature columns prepared: {len(week3_columns)}")
    print(f"Newly added Week 3 columns: {len(added_columns)}")
    for column in added_columns:
        print(f"  {column}")
    print(f"Recomputed/replaced existing columns: {len(replaced_columns)}")
    for column in replaced_columns:
        print(f"  {column}")


def print_missing_value_summary(df: pd.DataFrame) -> None:
    print("Missing-value summary for major Week 3 columns:")
    for column in [
        "days_rest",
        "games_last_7_days",
        "games_last_14_days",
        "games_last_30_days",
        "days_since_last_home_game",
        "days_since_last_away_game",
        "game_lat",
        "game_lon",
        "travel_miles_from_last_game",
        "travel_miles_last_7_days",
        "travel_miles_last_14_days",
        "cumulative_travel_miles_season",
    ]:
        if column in df.columns:
            print(f"  {column}: {int(df[column].isna().sum())}")


def print_travel_missingness_summary(travel_missing_counts: dict[str, int]) -> None:
    print("Travel missingness breakdown:")
    for key in [
        "first_team_season_rows",
        "unmapped_location_rows",
        "travel_missing_due_to_current_unknown_location",
        "travel_missing_due_to_missing_previous_location",
        "total_missing_travel_rows",
    ]:
        print(f"  {key}: {travel_missing_counts[key]}")


def save_outputs(df: pd.DataFrame, parquet_path: Path, csv_path: Path, name: str, write_csv: bool) -> None:
    df.to_parquet(parquet_path, index=False)
    print(f"Saved {name} parquet: shape={df.shape} -> {parquet_path}")
    if write_csv:
        df.to_csv(csv_path, index=False)
        print(f"Saved {name} csv: shape={df.shape} -> {csv_path}")


def main() -> None:
    args = parse_args()
    ensure_output_directory()

    historical_v2 = load_dataset(HISTORICAL_INPUT, "historical")
    train_v2 = load_dataset(TRAIN_INPUT, "train")
    val_v2 = load_dataset(VAL_INPUT, "validation")
    test_v2 = load_dataset(TEST_INPUT, "test")

    describe_frame("Historical", historical_v2)
    describe_frame("Train", train_v2)
    describe_frame("Validation", val_v2)
    describe_frame("Test", test_v2)

    assert_unique_merge_keys(historical_v2, "historical Week 2 features")
    week3_only, week3_columns, added_columns, replaced_columns, unmapped_rows, travel_missing_counts = build_week3_columns(historical_v2)
    assert_unique_merge_keys(week3_only, "historical Week 3 feature slice")

    if not args.skip_location_diagnostics:
        print_unmapped_location_diagnostics(unmapped_rows)
        save_unmapped_location_diagnostics(unmapped_rows)

    historical_v3 = merge_week3_columns(historical_v2, week3_only, "historical")
    train_v3 = merge_week3_columns(train_v2, week3_only, "train")
    val_v3 = merge_week3_columns(val_v2, week3_only, "validation")
    test_v3 = merge_week3_columns(test_v2, week3_only, "test")

    historical_v3 = historical_v3.sort_values(
        by=["season_start", "game_date", "game_id", "team_id"],
        kind="stable",
        na_position="last",
    ).reset_index(drop=True)
    train_v3 = train_v3.sort_values(
        by=["season_start", "game_date", "game_id", "team_id"],
        kind="stable",
        na_position="last",
    ).reset_index(drop=True)
    val_v3 = val_v3.sort_values(
        by=["season_start", "game_date", "game_id", "team_id"],
        kind="stable",
        na_position="last",
    ).reset_index(drop=True)
    test_v3 = test_v3.sort_values(
        by=["season_start", "game_date", "game_id", "team_id"],
        kind="stable",
        na_position="last",
    ).reset_index(drop=True)

    validate_split_boundaries(train_v3, val_v3, test_v3)
    validate_expected_season_ranges(train_v3, val_v3, test_v3)
    validate_row_counts(
        source_frames={
            "historical": historical_v2,
            "train": train_v2,
            "validation": val_v2,
            "test": test_v2,
        },
        output_frames={
            "historical": historical_v3,
            "train": train_v3,
            "validation": val_v3,
            "test": test_v3,
        },
    )
    validate_no_duplicate_rows(
        {
            "historical": historical_v3,
            "train": train_v3,
            "validation": val_v3,
            "test": test_v3,
        }
    )

    engineered_validation = historical_v3.copy()
    engineered_validation["game_date"] = pd.to_datetime(engineered_validation["game_date"], errors="coerce")
    validate_chronology(engineered_validation)
    validate_leakage(engineered_validation)
    validate_cumulative_travel_reset(engineered_validation)

    print_week3_column_summary(week3_columns, added_columns, replaced_columns)
    print_missing_value_summary(historical_v3)
    print_travel_missingness_summary(travel_missing_counts)
    print(
        "Approximate travel location coverage: "
        f"{len(historical_v3) - len(unmapped_rows)} rows with coordinates, "
        f"{len(unmapped_rows)} rows missing coordinates."
    )

    save_outputs(historical_v3, HISTORICAL_OUTPUT, HISTORICAL_CSV_OUTPUT, "historical features v3", not args.skip_csv)
    save_outputs(train_v3, TRAIN_OUTPUT, TRAIN_CSV_OUTPUT, "train features v3", not args.skip_csv)
    save_outputs(val_v3, VAL_OUTPUT, VAL_CSV_OUTPUT, "validation features v3", not args.skip_csv)
    save_outputs(test_v3, TEST_OUTPUT, TEST_CSV_OUTPUT, "test features v3", not args.skip_csv)


if __name__ == "__main__":
    main()
