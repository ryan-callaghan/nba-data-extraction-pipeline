from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parent))
    from utils import (
        PROCESSED_DIR,
        RAW_DIR,
        RAW_SEASON_DIR,
        ensure_data_directories,
        first_non_null_column,
        parse_season_start,
    )
else:
    from .utils import (
        PROCESSED_DIR,
        RAW_DIR,
        RAW_SEASON_DIR,
        ensure_data_directories,
        first_non_null_column,
        parse_season_start,
    )

MERGED_RAW_OUTPUT = RAW_DIR / "historical_team_games_raw.csv"
CLEAN_OUTPUT = PROCESSED_DIR / "historical_team_games_clean.parquet"


def load_season_files() -> pd.DataFrame:
    season_files = sorted(RAW_SEASON_DIR.glob("*.csv"))
    if not season_files:
        raise FileNotFoundError(
            f"No season CSV files found in {RAW_SEASON_DIR}. Run the extraction script first."
        )

    frames: list[pd.DataFrame] = []
    for file_path in season_files:
        frame = pd.read_csv(file_path)
        frame["source_season_file"] = frame.get("source_season_file", file_path.name)
        frame["source_file_path"] = str(file_path)
        frames.append(frame)

    return pd.concat(frames, ignore_index=True)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    normalized.columns = [column.upper() for column in normalized.columns]
    return normalized


def parse_game_dates(raw_dates: pd.Series) -> pd.Series:
    """
    Parse mixed historical date formats from nba_api outputs.

    Older rows may be plain dates like `1946-11-01` while newer fallback rows can
    include ISO timestamps like `2025-04-13T00:00:00`. Pandas can mis-handle mixed
    formats when it tries to apply one inferred format across the whole series, so
    this function parses in explicit passes.
    """

    date_strings = raw_dates.astype("string")
    parsed = pd.to_datetime(date_strings, errors="coerce", format="%Y-%m-%d")

    missing_mask = parsed.isna() & date_strings.notna()
    if missing_mask.any():
        parsed.loc[missing_mask] = pd.to_datetime(
            date_strings.loc[missing_mask],
            errors="coerce",
            format="%Y-%m-%dT%H:%M:%S",
        )

    missing_mask = parsed.isna() & date_strings.notna()
    if missing_mask.any():
        parsed.loc[missing_mask] = pd.to_datetime(
            date_strings.loc[missing_mask],
            errors="coerce",
        )

    return parsed


def fill_derived_stat_columns(df: pd.DataFrame) -> pd.DataFrame:
    filled = df.copy()

    fg_pct_mask = (
        filled["fg_pct"].isna()
        & filled["fgm"].notna()
        & filled["fga"].notna()
        & filled["fga"].ne(0)
    )
    filled.loc[fg_pct_mask, "fg_pct"] = (
        filled.loc[fg_pct_mask, "fgm"] / filled.loc[fg_pct_mask, "fga"]
    )

    fg3_pct_mask = (
        filled["fg3_pct"].isna()
        & filled["fg3m"].notna()
        & filled["fg3a"].notna()
        & filled["fg3a"].ne(0)
    )
    filled.loc[fg3_pct_mask, "fg3_pct"] = (
        filled.loc[fg3_pct_mask, "fg3m"] / filled.loc[fg3_pct_mask, "fg3a"]
    )

    ft_pct_mask = (
        filled["ft_pct"].isna()
        & filled["ftm"].notna()
        & filled["fta"].notna()
        & filled["fta"].ne(0)
    )
    filled.loc[ft_pct_mask, "ft_pct"] = (
        filled.loc[ft_pct_mask, "ftm"] / filled.loc[ft_pct_mask, "fta"]
    )

    reb_mask = (
        filled["reb"].isna()
        & filled["oreb"].notna()
        & filled["dreb"].notna()
    )
    filled.loc[reb_mask, "reb"] = (
        filled.loc[reb_mask, "oreb"] + filled.loc[reb_mask, "dreb"]
    )

    return filled


def standardize_games(df: pd.DataFrame) -> pd.DataFrame:
    working = normalize_columns(df)

    standardized = pd.DataFrame(index=working.index)
    standardized["game_id"] = first_non_null_column(working, ["GAME_ID"]).astype("string")
    standardized["team_id"] = pd.to_numeric(
        first_non_null_column(working, ["TEAM_ID"]),
        errors="coerce",
    ).astype("Int64")
    standardized["team_abbreviation"] = first_non_null_column(
        working,
        ["TEAM_ABBREVIATION", "TEAM_ABBREVIATION_HOME", "TEAM_ABBREVIATION_AWAY"],
    ).astype("string")
    standardized["team_name"] = first_non_null_column(
        working,
        ["TEAM_NAME", "TEAM_CITY", "TEAM"],
    ).astype("string")
    standardized["season"] = first_non_null_column(
        working,
        ["SEASON", "SEASON_YEAR"],
    ).astype("string")

    missing_season_mask = standardized["season"].fillna("").eq("")
    if "SOURCE_SEASON_FILE" in working.columns:
        inferred_season = (
            working["SOURCE_SEASON_FILE"]
            .astype("string")
            .str.replace(".csv", "", regex=False)
        )
        standardized.loc[missing_season_mask, "season"] = inferred_season.loc[missing_season_mask]

    standardized["season_start"] = standardized["season"].map(parse_season_start).astype("Int64")
    standardized["game_date"] = parse_game_dates(
        first_non_null_column(working, ["GAME_DATE", "GAME_DATE_EST"])
    )
    standardized["matchup"] = first_non_null_column(working, ["MATCHUP"]).astype("string")
    standardized["home"] = standardized["matchup"].str.contains("vs\\.", case=False, na=False).astype(int)
    standardized["away"] = standardized["matchup"].str.contains("@", regex=False, na=False).astype(int)
    standardized["win_loss"] = first_non_null_column(working, ["WL"]).astype("string")
    standardized["win"] = standardized["win_loss"].eq("W").astype(int)

    stat_columns = {
        "pts": ["PTS"],
        "fgm": ["FGM"],
        "fga": ["FGA"],
        "fg_pct": ["FG_PCT"],
        "fg3m": ["FG3M"],
        "fg3a": ["FG3A"],
        "fg3_pct": ["FG3_PCT"],
        "ftm": ["FTM"],
        "fta": ["FTA"],
        "ft_pct": ["FT_PCT"],
        "oreb": ["OREB"],
        "dreb": ["DREB"],
        "reb": ["REB"],
        "ast": ["AST"],
        "stl": ["STL"],
        "blk": ["BLK"],
        "tov": ["TOV"],
        "pf": ["PF"],
        "plus_minus": ["PLUS_MINUS"],
    }

    for output_column, candidates in stat_columns.items():
        standardized[output_column] = pd.to_numeric(
            first_non_null_column(working, candidates),
            errors="coerce",
        )

    standardized["source_season_file"] = first_non_null_column(working, ["SOURCE_SEASON_FILE"]).astype("string")
    standardized["source_endpoint"] = first_non_null_column(working, ["SOURCE_ENDPOINT"]).astype("string")
    standardized["source_file_path"] = first_non_null_column(working, ["SOURCE_FILE_PATH"]).astype("string")

    return fill_derived_stat_columns(standardized)


def print_validation_summary(df: pd.DataFrame) -> None:
    print(f"Dataset shape: {df.shape}")

    date_min = df["game_date"].min()
    date_max = df["game_date"].max()
    print(f"Game date range: {date_min} to {date_max}")

    unique_seasons = df["season"].dropna().nunique()
    print(f"Unique seasons: {unique_seasons}")

    game_id_group_sizes = df.groupby("game_id", dropna=False).size().value_counts().sort_index()
    print("game_id occurrence counts:")
    print(game_id_group_sizes.to_string())

    failed_date_parse = df["game_date"].isna().sum()
    if failed_date_parse:
        print(f"WARNING: {failed_date_parse} rows have unparseable game_date values.")

    duplicate_rows = df.duplicated().sum()
    if duplicate_rows:
        print(f"WARNING: {duplicate_rows} fully duplicated rows detected.")


def main() -> None:
    ensure_data_directories()

    merged = load_season_files()
    merged.to_csv(MERGED_RAW_OUTPUT, index=False)
    print(f"Saved merged raw CSV to {MERGED_RAW_OUTPUT}")

    cleaned = standardize_games(merged)
    cleaned = cleaned.sort_values(
        by=["season_start", "game_date", "game_id", "team_id"],
        kind="stable",
        na_position="last",
    ).reset_index(drop=True)

    print_validation_summary(cleaned)

    cleaned.to_parquet(CLEAN_OUTPUT, index=False)
    print(f"Saved cleaned parquet to {CLEAN_OUTPUT}")


if __name__ == "__main__":
    main()
