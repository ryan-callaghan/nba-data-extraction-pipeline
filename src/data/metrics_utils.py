from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def ensure_numeric_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Return a copy where the requested columns exist and are numeric."""
    enriched = df.copy()
    for column in columns:
        if column not in enriched.columns:
            enriched[column] = np.nan
        enriched[column] = pd.to_numeric(enriched[column], errors="coerce")
    return enriched


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Safely divide two aligned series, returning NaN where the denominator is zero."""
    result = pd.Series(np.nan, index=numerator.index, dtype="float64")
    valid_mask = denominator.notna() & denominator.ne(0)
    if valid_mask.any():
        result.loc[valid_mask] = numerator.loc[valid_mask] / denominator.loc[valid_mask]
    return result


def estimate_possessions(df: pd.DataFrame) -> pd.Series:
    """
    Estimate possessions from team-game box score data.

    This is the common Dean Oliver-style estimate:
    possessions_est = fga - oreb + tov + 0.44 * fta
    """
    return (
        df["fga"].fillna(0.0)
        - df["oreb"].fillna(0.0)
        + df["tov"].fillna(0.0)
        + (0.44 * df["fta"].fillna(0.0))
    )


def _reverse_two_team_group(values: pd.Series) -> pd.Series:
    """Return the opponent value inside a two-row team-game group."""
    if len(values) != 2:
        return pd.Series(np.nan, index=values.index, dtype="float64")
    return pd.Series(values.iloc[::-1].to_numpy(), index=values.index)


def add_advanced_metrics(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Add advanced team-game metrics and honest class-project proxies.

    `ts_pct` uses the exact requested formula:
        pts / (2 * (fga + 0.44 * fta))

    `per_proxy` is intentionally *not* official Hollinger PER. It is a simplified
    team-game proxy based on the columns available in this project:
        pts + reb + ast + stl + blk - (fga - fgm) - (fta - ftm) - tov

    `rapm_proxy` is intentionally *not* true Regularized Adjusted Plus-Minus. True
    RAPM requires possession-level / lineup-level context that is not present here,
    so this pipeline uses team-game `plus_minus` as a transparent proxy.
    """
    required_columns = [
        "pts",
        "fgm",
        "fga",
        "fg3m",
        "ftm",
        "fta",
        "oreb",
        "reb",
        "ast",
        "stl",
        "blk",
        "tov",
        "plus_minus",
    ]
    enriched = ensure_numeric_columns(df, required_columns)

    ts_denominator = 2.0 * (enriched["fga"] + (0.44 * enriched["fta"]))
    enriched["ts_pct"] = safe_divide(enriched["pts"], ts_denominator)
    enriched["per_proxy"] = (
        enriched["pts"].fillna(0.0)
        + enriched["reb"].fillna(0.0)
        + enriched["ast"].fillna(0.0)
        + enriched["stl"].fillna(0.0)
        + enriched["blk"].fillna(0.0)
        - (enriched["fga"].fillna(0.0) - enriched["fgm"].fillna(0.0))
        - (enriched["fta"].fillna(0.0) - enriched["ftm"].fillna(0.0))
        - enriched["tov"].fillna(0.0)
    )
    enriched["rapm_proxy"] = enriched["plus_minus"]
    enriched["efg_pct"] = safe_divide(
        enriched["fgm"] + (0.5 * enriched["fg3m"].fillna(0.0)),
        enriched["fga"],
    )
    enriched["ast_to_tov_ratio"] = safe_divide(enriched["ast"], enriched["tov"])
    enriched["possessions_est"] = estimate_possessions(enriched)
    enriched["off_rating_est"] = 100.0 * safe_divide(
        enriched["pts"],
        enriched["possessions_est"],
    )

    added_columns = [
        "ts_pct",
        "per_proxy",
        "rapm_proxy",
        "efg_pct",
        "ast_to_tov_ratio",
        "possessions_est",
        "off_rating_est",
    ]
    return enriched, added_columns


def add_matchup_context(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Add opponent-context features from the paired team row in the same game.

    These are derived from the two team rows already present in the dataset and do
    not attempt to reconstruct possession-level or lineup-level detail.
    """
    matchup_columns = [
        "pts",
        "reb",
        "possessions_est",
        "off_rating_est",
        "days_rest",
        "games_in_last_7_days",
    ]
    enriched = df.copy()

    for column in matchup_columns:
        if column in enriched.columns:
            opponent_column = f"opp_{column}"
            enriched[opponent_column] = (
                enriched.groupby("game_id", dropna=False)[column]
                .transform(_reverse_two_team_group)
                .astype("float64")
            )

    if "opp_pts" in enriched.columns:
        enriched["pts_margin"] = enriched["pts"] - enriched["opp_pts"]
    if "opp_reb" in enriched.columns:
        enriched["reb_margin"] = enriched["reb"] - enriched["opp_reb"]
    if "opp_off_rating_est" in enriched.columns:
        enriched["def_rating_est"] = enriched["opp_off_rating_est"]
        enriched["net_rating_est"] = enriched["off_rating_est"] - enriched["def_rating_est"]
    if "opp_days_rest" in enriched.columns:
        enriched["rest_advantage"] = enriched["days_rest"] - enriched["opp_days_rest"]

    added_columns = [
        "opp_pts",
        "opp_reb",
        "opp_possessions_est",
        "opp_off_rating_est",
        "opp_days_rest",
        "opp_games_in_last_7_days",
        "pts_margin",
        "reb_margin",
        "def_rating_est",
        "net_rating_est",
        "rest_advantage",
    ]
    return enriched, [column for column in added_columns if column in enriched.columns]
