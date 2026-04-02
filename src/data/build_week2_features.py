from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parent))
    from injury_utils import INJURY_FEATURE_COLUMNS, add_injury_features
    from metrics_utils import add_advanced_metrics, add_matchup_context
    from utils import PROCESSED_DIR
else:
    from .injury_utils import INJURY_FEATURE_COLUMNS, add_injury_features
    from .metrics_utils import add_advanced_metrics, add_matchup_context
    from .utils import PROCESSED_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_DIR = PROJECT_ROOT / "data" / "features"

HISTORICAL_INPUT = PROCESSED_DIR / "historical_team_games_clean.parquet"
TRAIN_INPUT = PROCESSED_DIR / "train_1946_2016.parquet"
VAL_INPUT = PROCESSED_DIR / "val_2017_2020.parquet"
TEST_INPUT = PROCESSED_DIR / "test_2021_2025.parquet"

HISTORICAL_OUTPUT = FEATURES_DIR / "historical_features.parquet"
TRAIN_OUTPUT = FEATURES_DIR / "train_features.parquet"
VAL_OUTPUT = FEATURES_DIR / "val_features.parquet"
TEST_OUTPUT = FEATURES_DIR / "test_features.parquet"
HISTORICAL_CSV_OUTPUT = FEATURES_DIR / "historical_features.csv"
TRAIN_CSV_OUTPUT = FEATURES_DIR / "train_features.csv"
VAL_CSV_OUTPUT = FEATURES_DIR / "val_features.csv"
TEST_CSV_OUTPUT = FEATURES_DIR / "test_features.csv"

TRAIN_END_SEASON = 2016
VAL_END_SEASON = 2020
DEFAULT_ROLLING_WINDOWS = (3, 5, 10)

ROLLING_METRIC_SPECS = {
    "pts": "pts",
    "fg_pct": "fg_pct",
    "ts_pct": "ts_pct",
    "efg_pct": "efg_pct",
    "reb": "reb",
    "ast": "ast",
    "tov": "tov",
    "plus_minus": "plus_minus",
    "per_proxy": "per_proxy",
    "off_rating_est": "off_rating_est",
    "net_rating_est": "net_rating_est",
}

IDENTIFIER_COLUMNS = {
    "game_id",
    "team_id",
    "team_abbreviation",
    "team_name",
    "season",
    "season_start",
    "game_date",
    "matchup",
    "source_season_file",
    "source_endpoint",
    "source_file_path",
}
LABEL_COLUMNS = {"win", "win_loss"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build Week 2 NBA team-game features with honest advanced-metric proxies, "
            "rolling pregame context, optional injury integration, and train-only scaling."
        )
    )
    parser.add_argument(
        "--injury-report",
        type=Path,
        default=None,
        help=(
            "Optional path to a user-supplied CSV/parquet injury report. If omitted, "
            "the script will look for data/external/injury_reports.(csv|parquet)."
        ),
    )
    parser.add_argument(
        "--rolling-windows",
        type=str,
        default="3,5,10",
        help="Comma-separated rolling windows to compute, for example '3,5,10'.",
    )
    return parser.parse_args()


def parse_rolling_windows(raw_value: str) -> tuple[int, ...]:
    windows = []
    for part in raw_value.split(","):
        stripped = part.strip()
        if not stripped:
            continue
        window = int(stripped)
        if window <= 0:
            raise ValueError("Rolling windows must be positive integers.")
        windows.append(window)

    deduped = tuple(sorted(set(windows)))
    if not deduped:
        raise ValueError("At least one rolling window must be provided.")
    return deduped


def ensure_feature_directory() -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset(path: Path, name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required input parquet for {name}: {path}")
    frame = pd.read_parquet(path)
    print(f"Loaded {name}: shape={frame.shape} from {path}")
    return frame


def describe_season_range(name: str, frame: pd.DataFrame) -> None:
    print(
        f"{name} season_start range: "
        f"{frame['season_start'].min()} to {frame['season_start'].max()}"
    )
    print(f"{name} game_date range: {frame['game_date'].min()} to {frame['game_date'].max()}")


def sort_team_games(df: pd.DataFrame) -> pd.DataFrame:
    sorted_df = df.copy()
    sorted_df["game_date"] = pd.to_datetime(sorted_df["game_date"], errors="coerce")
    sorted_df = sorted_df.sort_values(
        by=["team_id", "game_date", "game_id"],
        kind="stable",
    ).reset_index(drop=True)
    return sorted_df


def add_schedule_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    enriched = df.copy()
    grouped = enriched.groupby("team_id", dropna=False, sort=False)

    enriched["days_rest"] = grouped["game_date"].diff().dt.days
    enriched["back_to_back"] = enriched["days_rest"].eq(1).astype(int)

    def _games_in_last_n_days(dates: pd.Series, lookback_days: int = 7) -> pd.Series:
        values = dates.tolist()
        counts: list[float] = []
        for index, current in enumerate(values):
            if pd.isna(current):
                counts.append(np.nan)
                continue

            count = 0
            prior_index = index - 1
            while prior_index >= 0:
                prior = values[prior_index]
                if pd.isna(prior):
                    prior_index -= 1
                    continue

                if (current - prior).days <= lookback_days:
                    count += 1
                    prior_index -= 1
                    continue
                break
            counts.append(float(count))
        return pd.Series(counts, index=dates.index, dtype="float64")

    enriched["games_in_last_7_days"] = grouped["game_date"].transform(_games_in_last_n_days)

    added_columns = ["days_rest", "back_to_back", "games_in_last_7_days"]
    return enriched, added_columns


def add_rolling_features(
    df: pd.DataFrame,
    windows: Sequence[int],
) -> tuple[pd.DataFrame, list[str]]:
    enriched = df.copy()
    grouped = enriched.groupby("team_id", dropna=False, sort=False)
    added_columns: list[str] = []

    for base_column, feature_prefix in ROLLING_METRIC_SPECS.items():
        shifted = grouped[base_column].shift(1)
        for window in windows:
            column_name = f"{feature_prefix}_last{window}"
            enriched[column_name] = (
                shifted.groupby(enriched["team_id"], dropna=False)
                .rolling(window=window, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )
            added_columns.append(column_name)

    shifted_win = grouped["win"].shift(1)
    for window in windows:
        column_name = f"win_rate_last{window}"
        enriched[column_name] = (
            shifted_win.groupby(enriched["team_id"], dropna=False)
            .rolling(window=window, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )
        added_columns.append(column_name)

    return enriched, added_columns


def build_normalization_feature_columns(
    df: pd.DataFrame,
    windows: Sequence[int],
) -> list[str]:
    explicit_feature_columns = {
        "home",
        "away",
        "days_rest",
        "back_to_back",
        "games_in_last_7_days",
        "opp_days_rest",
        "opp_games_in_last_7_days",
        "rest_advantage",
        *INJURY_FEATURE_COLUMNS,
    }

    rolling_suffixes = tuple(f"_last{window}" for window in windows)
    rolling_columns = {column for column in df.columns if column.endswith(rolling_suffixes)}
    numeric_columns = set(df.select_dtypes(include=[np.number]).columns)

    feature_columns = sorted(
        (
            explicit_feature_columns
            | rolling_columns
        )
        & numeric_columns
        - IDENTIFIER_COLUMNS
        - LABEL_COLUMNS
    )
    return feature_columns


def fit_train_scaler(train_df: pd.DataFrame, feature_columns: Sequence[str]) -> dict[str, tuple[float, float]]:
    scaler_params: dict[str, tuple[float, float]] = {}
    for column in feature_columns:
        series = pd.to_numeric(train_df[column], errors="coerce")
        mean = float(series.mean())
        std = float(series.std(ddof=0))
        if np.isnan(std) or std == 0.0:
            std = 1.0
        scaler_params[column] = (mean, std)
    return scaler_params


def apply_scaler(
    df: pd.DataFrame,
    scaler_params: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    scaled = df.copy()
    for column, (mean, std) in scaler_params.items():
        numeric_series = pd.to_numeric(scaled[column], errors="coerce")
        scaled[f"norm_{column}"] = (numeric_series - mean) / std
    return scaled


def validate_split_boundaries(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    train_seasons = set(train_df["season_start"].dropna().astype(int).tolist())
    val_seasons = set(val_df["season_start"].dropna().astype(int).tolist())
    test_seasons = set(test_df["season_start"].dropna().astype(int).tolist())

    overlaps = {
        "train/val": train_seasons & val_seasons,
        "train/test": train_seasons & test_seasons,
        "val/test": val_seasons & test_seasons,
    }
    for name, overlap in overlaps.items():
        if overlap:
            raise RuntimeError(f"Season overlap detected for {name}: {sorted(overlap)}")

    print("Verified there is no season overlap across train, validation, and test.")


def validate_row_counts(
    source_frames: dict[str, pd.DataFrame],
    feature_frames: dict[str, pd.DataFrame],
) -> None:
    for split_name, source in source_frames.items():
        engineered = feature_frames[split_name]
        if len(source) != len(engineered):
            raise RuntimeError(
                f"Row-count mismatch for {split_name}: source={len(source)}, "
                f"engineered={len(engineered)}"
            )
        print(f"Row-count check passed for {split_name}: {len(source)} rows.")


def validate_rolling_leakage(df: pd.DataFrame, windows: Sequence[int]) -> None:
    first_game_mask = (
        df.groupby("team_id", dropna=False, sort=False).cumcount().eq(0)
    )
    sample_columns = [f"pts_last{window}" for window in windows if f"pts_last{window}" in df.columns]
    for column in sample_columns:
        non_null_first_games = int(df.loc[first_game_mask, column].notna().sum())
        if non_null_first_games:
            raise RuntimeError(
                f"Rolling leakage check failed: first team games should have NaN in {column}."
            )
    print("Verified rolling features are shifted and do not include the current game.")


def print_nan_summary(df: pd.DataFrame) -> None:
    important_columns = [
        "ts_pct",
        "per_proxy",
        "rapm_proxy",
        "days_rest",
        "pts_last5",
        "ts_pct_last5",
        "win_rate_last5",
        "injury_report_available",
        "missing_usage_weight",
    ]
    print("NaN counts for selected engineered columns:")
    for column in important_columns:
        if column in df.columns:
            print(f"  {column}: {int(df[column].isna().sum())}")


def split_engineered_history(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = df[df["season_start"] <= TRAIN_END_SEASON].copy()
    val_df = df[
        (df["season_start"] >= TRAIN_END_SEASON + 1)
        & (df["season_start"] <= VAL_END_SEASON)
    ].copy()
    test_df = df[df["season_start"] >= VAL_END_SEASON + 1].copy()
    return train_df, val_df, test_df


def save_feature_outputs(df: pd.DataFrame, parquet_path: Path, csv_path: Path, name: str) -> None:
    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False)
    print(f"Saved {name} parquet: shape={df.shape} -> {parquet_path}")
    print(f"Saved {name} csv: shape={df.shape} -> {csv_path}")


def main() -> None:
    args = parse_args()
    rolling_windows = parse_rolling_windows(args.rolling_windows)
    ensure_feature_directory()

    historical_source = load_dataset(HISTORICAL_INPUT, "historical")
    train_source = load_dataset(TRAIN_INPUT, "train")
    val_source = load_dataset(VAL_INPUT, "validation")
    test_source = load_dataset(TEST_INPUT, "test")

    describe_season_range("Historical", historical_source)
    describe_season_range("Train", train_source)
    describe_season_range("Validation", val_source)
    describe_season_range("Test", test_source)

    engineered = sort_team_games(historical_source)
    original_columns = list(engineered.columns)

    engineered, advanced_columns = add_advanced_metrics(engineered)
    engineered, schedule_columns = add_schedule_features(engineered)
    engineered, matchup_columns = add_matchup_context(engineered)
    engineered, rolling_columns = add_rolling_features(engineered, windows=rolling_windows)
    engineered, injury_columns, injury_message = add_injury_features(
        engineered,
        project_root=PROJECT_ROOT,
        injury_report_path=args.injury_report,
    )

    new_columns = [
        column for column in engineered.columns if column not in original_columns
    ]
    print(f"Added {len(new_columns)} engineered columns.")
    print(
        "Feature groups added: "
        f"advanced={len(advanced_columns)}, "
        f"schedule={len(schedule_columns)}, "
        f"matchup={len(matchup_columns)}, "
        f"rolling={len(rolling_columns)}, "
        f"injury={len(injury_columns)}"
    )
    print(injury_message)

    train_features, val_features, test_features = split_engineered_history(engineered)
    validate_split_boundaries(train_features, val_features, test_features)
    validate_row_counts(
        source_frames={
            "historical": historical_source,
            "train": train_source,
            "validation": val_source,
            "test": test_source,
        },
        feature_frames={
            "historical": engineered,
            "train": train_features,
            "validation": val_features,
            "test": test_features,
        },
    )
    validate_rolling_leakage(engineered, windows=rolling_windows)
    print_nan_summary(engineered)

    feature_columns_to_scale = build_normalization_feature_columns(
        train_features,
        windows=rolling_windows,
    )
    scaler_params = fit_train_scaler(train_features, feature_columns_to_scale)
    print(
        f"Fitted normalization parameters on train only for "
        f"{len(feature_columns_to_scale)} feature columns."
    )

    train_features = apply_scaler(train_features, scaler_params)
    val_features = apply_scaler(val_features, scaler_params)
    test_features = apply_scaler(test_features, scaler_params)
    print("Applied the train-fitted scaler to validation and test without refitting.")

    engineered = engineered.sort_values(
        by=["season_start", "game_date", "game_id", "team_id"],
        kind="stable",
        na_position="last",
    ).reset_index(drop=True)
    train_features = train_features.sort_values(
        by=["season_start", "game_date", "game_id", "team_id"],
        kind="stable",
        na_position="last",
    ).reset_index(drop=True)
    val_features = val_features.sort_values(
        by=["season_start", "game_date", "game_id", "team_id"],
        kind="stable",
        na_position="last",
    ).reset_index(drop=True)
    test_features = test_features.sort_values(
        by=["season_start", "game_date", "game_id", "team_id"],
        kind="stable",
        na_position="last",
    ).reset_index(drop=True)

    save_feature_outputs(engineered, HISTORICAL_OUTPUT, HISTORICAL_CSV_OUTPUT, "historical features")
    save_feature_outputs(train_features, TRAIN_OUTPUT, TRAIN_CSV_OUTPUT, "train features")
    save_feature_outputs(val_features, VAL_OUTPUT, VAL_CSV_OUTPUT, "validation features")
    save_feature_outputs(test_features, TEST_OUTPUT, TEST_CSV_OUTPUT, "test features")


if __name__ == "__main__":
    main()
