from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parent))
    from utils import PROCESSED_DIR, ensure_data_directories
else:
    from .utils import PROCESSED_DIR, ensure_data_directories

CLEAN_INPUT = PROCESSED_DIR / "historical_team_games_clean.parquet"
TRAIN_END_SEASON = 2016
VAL_END_SEASON = 2020

TRAIN_OUTPUT = PROCESSED_DIR / "train_1946_2016.parquet"
VAL_OUTPUT = PROCESSED_DIR / "val_2017_2020.parquet"
TEST_OUTPUT = PROCESSED_DIR / "test_2021_2025.parquet"


def season_range_label(seasons: set[int]) -> str:
    if not seasons:
        return "empty"
    return f"{min(seasons)} to {max(seasons)}"


def describe_split(name: str, frame: pd.DataFrame) -> None:
    print(f"{name} shape: {frame.shape}")
    print(
        f"{name} season_start range: "
        f"{frame['season_start'].min()} to {frame['season_start'].max()}"
    )
    print(f"{name} game_date range: {frame['game_date'].min()} to {frame['game_date'].max()}")


def main() -> None:
    ensure_data_directories()

    if not CLEAN_INPUT.exists():
        raise FileNotFoundError(
            f"Missing cleaned parquet at {CLEAN_INPUT}. Run clean_games.py first."
        )

    df = pd.read_parquet(CLEAN_INPUT)
    if "season_start" not in df.columns:
        raise ValueError("Expected column 'season_start' in cleaned dataset.")

    train = df[df["season_start"] <= TRAIN_END_SEASON].copy()
    val = df[
        (df["season_start"] >= TRAIN_END_SEASON + 1)
        & (df["season_start"] <= VAL_END_SEASON)
    ].copy()
    test = df[df["season_start"] >= VAL_END_SEASON + 1].copy()

    train_seasons = set(train["season_start"].dropna().astype(int).unique().tolist())
    val_seasons = set(val["season_start"].dropna().astype(int).unique().tolist())
    test_seasons = set(test["season_start"].dropna().astype(int).unique().tolist())

    split_seasons = {
        "train": train_seasons,
        "validation": val_seasons,
        "test": test_seasons,
    }

    split_items = list(split_seasons.items())
    for index, (left_name, left_seasons) in enumerate(split_items):
        for right_name, right_seasons in split_items[index + 1:]:
            overlap = sorted(left_seasons & right_seasons)
            if overlap:
                raise RuntimeError(
                    f"{left_name}/{right_name} season overlap detected: {overlap}"
                )

    all_split_seasons = train_seasons | val_seasons | test_seasons
    source_seasons = set(df["season_start"].dropna().astype(int).unique().tolist())
    missing_seasons = sorted(source_seasons - all_split_seasons)
    if missing_seasons:
        raise RuntimeError(f"Some seasons were not assigned to a split: {missing_seasons}")

    train.to_parquet(TRAIN_OUTPUT, index=False)
    val.to_parquet(VAL_OUTPUT, index=False)
    test.to_parquet(TEST_OUTPUT, index=False)

    describe_split("Train", train)
    describe_split("Validation", val)
    describe_split("Test", test)
    print(f"Train seasons: {season_range_label(train_seasons)}")
    print(f"Validation seasons: {season_range_label(val_seasons)}")
    print(f"Test seasons: {season_range_label(test_seasons)}")
    print("Verified there is no overlap across train, validation, and test seasons.")


if __name__ == "__main__":
    main()
