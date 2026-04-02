from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if __package__ in (None, ""):
    import sys

    sys.path.append(str(Path(__file__).resolve().parent))
    from metrics import build_calibration_frame, clip_probabilities, confidence_from_probability, predictive_entropy
else:
    from .metrics import build_calibration_frame, clip_probabilities, confidence_from_probability, predictive_entropy

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_V3_DIR = PROJECT_ROOT / "data" / "features_v3"
MODELS_DIR = PROJECT_ROOT / "models"
WEEK4_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "week4"
PREDICTIONS_DIR = WEEK4_OUTPUT_DIR / "predictions"
REPORTS_DIR = WEEK4_OUTPUT_DIR / "reports"
CALIBRATION_DIR = REPORTS_DIR / "calibration"

TRAIN_INPUT = FEATURES_V3_DIR / "train_features_v3.parquet"
VAL_INPUT = FEATURES_V3_DIR / "val_features_v3.parquet"
TEST_INPUT = FEATURES_V3_DIR / "test_features_v3.parquet"

TARGET_COLUMN: Final[str] = "win"
IDENTIFIER_COLUMNS: Final[list[str]] = [
    "game_id",
    "team_id",
    "team_abbreviation",
    "team_name",
    "game_date",
    "season",
    "season_start",
    "matchup",
]
NON_FEATURE_COLUMNS: Final[set[str]] = {
    *IDENTIFIER_COLUMNS,
    TARGET_COLUMN,
    "win_loss",
    "source_season_file",
    "source_endpoint",
    "source_file_path",
    "era_label",
}
NORM_PREFIX = "norm_"
LEAKAGE_PRONE_CURRENT_GAME_COLUMNS: Final[set[str]] = {
    "pts",
    "fgm",
    "fga",
    "fg_pct",
    "fg3m",
    "fg3a",
    "fg3_pct",
    "ftm",
    "fta",
    "ft_pct",
    "oreb",
    "dreb",
    "reb",
    "ast",
    "stl",
    "blk",
    "tov",
    "pf",
    "plus_minus",
    "ts_pct",
    "per_proxy",
    "rapm_proxy",
    "efg_pct",
    "ast_to_tov_ratio",
    "possessions_est",
    "off_rating_est",
    "opp_pts",
    "opp_reb",
    "opp_possessions_est",
    "opp_off_rating_est",
    "pts_margin",
    "reb_margin",
    "def_rating_est",
    "net_rating_est",
}
SAFE_CURRENT_GAME_CONTEXT_COLUMNS: Final[set[str]] = {
    "home",
    "away",
    "days_rest",
    "back_to_back",
    "games_in_last_7_days",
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
    "opp_days_rest",
    "opp_games_in_last_7_days",
    "rest_advantage",
    "injury_report_available",
    "unavailable_player_count",
    "questionable_player_count",
    "doubtful_player_count",
    "out_player_count",
    "missing_usage_weight",
    "missing_minutes_weight",
    "adjusted_active_roster_size",
    "redistributed_usage_factor",
    "era_index",
    "era_early_era",
    "era_three_point_line_era",
    "era_slow_midrange_era",
    "era_pre_analytics_transition_era",
    "era_pace_and_space_era",
    "era_modern_spacing_era",
    "game_lat",
    "game_lon",
    "travel_miles_from_last_game",
    "travel_miles_last_7_days",
    "travel_miles_last_14_days",
    "cumulative_travel_miles_season",
    "returned_home_from_road_trip",
    "long_travel_flag",
}


@dataclass
class DatasetBundle:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


@dataclass
class FeatureSpec:
    feature_columns: list[str]
    excluded_columns: list[str]
    categorical_columns: list[str]
    numeric_columns: list[str]
    skipped_norm_columns: list[str]
    leakage_excluded_columns: list[str]


def ensure_output_directories() -> None:
    for path in [MODELS_DIR, WEEK4_OUTPUT_DIR, PREDICTIONS_DIR, REPORTS_DIR, CALIBRATION_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def load_feature_splits() -> DatasetBundle:
    train = pd.read_parquet(TRAIN_INPUT)
    val = pd.read_parquet(VAL_INPUT)
    test = pd.read_parquet(TEST_INPUT)
    print(f"Loaded train features: shape={train.shape} from {TRAIN_INPUT}")
    print(f"Loaded validation features: shape={val.shape} from {VAL_INPUT}")
    print(f"Loaded test features: shape={test.shape} from {TEST_INPUT}")
    return DatasetBundle(train=train, val=val, test=test)


def describe_split(name: str, df: pd.DataFrame) -> None:
    print(
        f"{name} season_start range: {df['season_start'].min()} to {df['season_start'].max()} | "
        f"game_date range: {df['game_date'].min()} to {df['game_date'].max()}"
    )


def validate_required_columns(df: pd.DataFrame, split_name: str) -> None:
    required = {*IDENTIFIER_COLUMNS, TARGET_COLUMN}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{split_name} is missing required columns: {missing}")


def validate_split_order(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    for name, frame in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        validate_required_columns(frame, split_name=name)

    for frame in (train_df, val_df, test_df):
        frame["game_date"] = pd.to_datetime(frame["game_date"], errors="coerce")
        frame["season_start"] = pd.to_numeric(frame["season_start"], errors="coerce")

    train_max_date = train_df["game_date"].max()
    val_min_date = val_df["game_date"].min()
    val_max_date = val_df["game_date"].max()
    test_min_date = test_df["game_date"].min()

    train_max_season = int(train_df["season_start"].max())
    val_min_season = int(val_df["season_start"].min())
    val_max_season = int(val_df["season_start"].max())
    test_min_season = int(test_df["season_start"].min())

    if not train_max_date < val_min_date:
        raise RuntimeError(f"Chronology violation: max(train_date)={train_max_date} is not before min(val_date)={val_min_date}.")
    if not val_max_date < test_min_date:
        raise RuntimeError(f"Chronology violation: max(val_date)={val_max_date} is not before min(test_date)={test_min_date}.")
    if not train_max_season < val_min_season:
        raise RuntimeError(
            f"Chronology violation: max(train season)={train_max_season} is not before min(val season)={val_min_season}."
        )
    if not val_max_season < test_min_season:
        raise RuntimeError(
            f"Chronology violation: max(val season)={val_max_season} is not before min(test season)={test_min_season}."
        )
    print("Verified strict chronological ordering across train, validation, and test splits.")


def infer_feature_spec(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> FeatureSpec:
    common_columns = set(train_df.columns) & set(val_df.columns) & set(test_df.columns)
    skipped_norm_columns = sorted(column for column in common_columns if column.startswith(NORM_PREFIX))

    leakage_excluded_columns = sorted(column for column in common_columns if column in LEAKAGE_PRONE_CURRENT_GAME_COLUMNS)
    candidate_columns = sorted(
        column
        for column in common_columns
        if (
            column not in NON_FEATURE_COLUMNS
            and not column.startswith(NORM_PREFIX)
            and column not in LEAKAGE_PRONE_CURRENT_GAME_COLUMNS
        )
    )

    feature_columns: list[str] = []
    excluded_columns = sorted(set(train_df.columns) - set(candidate_columns))
    categorical_columns: list[str] = []
    numeric_columns: list[str] = []

    for column in candidate_columns:
        train_dtype = train_df[column].dtype
        if pd.api.types.is_bool_dtype(train_dtype) or pd.api.types.is_numeric_dtype(train_dtype):
            if (
                "_last" in column
                or column.startswith("win_rate_last")
                or column in SAFE_CURRENT_GAME_CONTEXT_COLUMNS
            ):
                feature_columns.append(column)
                numeric_columns.append(column)
            continue

        # Student-friendly rule: only include text/categorical columns if we encode
        # them explicitly. `era_label` is excluded because Week 3 already provides
        # numeric `era_index` plus one-hot era columns.
        categorical_columns.append(column)

    if not feature_columns:
        raise RuntimeError("No numeric feature columns were selected for Week 4 modeling.")

    print(f"Selected {len(feature_columns)} modeling features.")
    print(f"Excluded {len(excluded_columns)} non-feature columns.")
    print(f"Skipped {len(skipped_norm_columns)} pre-normalized columns to avoid double-scaling.")
    print(f"Explicitly excluded {len(leakage_excluded_columns)} leakage-prone current-game columns.")
    if categorical_columns:
        print(f"Excluded unsupported non-numeric feature candidates: {categorical_columns}")
    if leakage_excluded_columns:
        print(f"Leakage-prone columns excluded from modeling: {leakage_excluded_columns}")
    return FeatureSpec(
        feature_columns=feature_columns,
        excluded_columns=excluded_columns,
        categorical_columns=categorical_columns,
        numeric_columns=numeric_columns,
        skipped_norm_columns=skipped_norm_columns,
        leakage_excluded_columns=leakage_excluded_columns,
    )


def build_random_forest_pipeline(feature_columns: list[str], config: dict[str, Any]) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    random_state=42,
                    n_jobs=-1,
                    **config,
                ),
            ),
        ]
    )


def build_scaled_linear_pipeline(feature_columns: list[str], estimator: Any) -> Pipeline:
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                feature_columns,
            )
        ],
        remainder="drop",
    )
    return Pipeline(steps=[("preprocess", preprocessing), ("model", estimator)])


def build_logistic_regression_pipeline(feature_columns: list[str], config: dict[str, Any]) -> Pipeline:
    estimator = LogisticRegression(
        random_state=42,
        max_iter=1000,
        **config,
    )
    return build_scaled_linear_pipeline(feature_columns, estimator)


def build_mlp_pipeline(feature_columns: list[str], config: dict[str, Any]) -> Pipeline:
    estimator = MLPClassifier(
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        max_iter=300,
        **config,
    )
    return build_scaled_linear_pipeline(feature_columns, estimator)


def get_model_candidates(feature_columns: list[str]) -> dict[str, list[tuple[str, Pipeline, dict[str, Any]]]]:
    return {
        "random_forest": [
            (
                "rf_depth12_leaf5",
                build_random_forest_pipeline(
                    feature_columns,
                    {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 5},
                ),
                {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 5},
            ),
            (
                "rf_depth18_leaf3",
                build_random_forest_pipeline(
                    feature_columns,
                    {"n_estimators": 400, "max_depth": 18, "min_samples_leaf": 3},
                ),
                {"n_estimators": 400, "max_depth": 18, "min_samples_leaf": 3},
            ),
        ],
        "logistic_regression": [
            (
                "logreg_c1",
                build_logistic_regression_pipeline(feature_columns, {"C": 1.0, "solver": "lbfgs"}),
                {"C": 1.0, "solver": "lbfgs"},
            ),
            (
                "logreg_c03",
                build_logistic_regression_pipeline(feature_columns, {"C": 0.3, "solver": "lbfgs"}),
                {"C": 0.3, "solver": "lbfgs"},
            ),
        ],
        "mlp": [
            (
                "mlp_64_32",
                build_mlp_pipeline(
                    feature_columns,
                    {"hidden_layer_sizes": (64, 32), "alpha": 1e-4, "learning_rate_init": 1e-3},
                ),
                {"hidden_layer_sizes": (64, 32), "alpha": 1e-4, "learning_rate_init": 1e-3},
            ),
            (
                "mlp_128_64",
                build_mlp_pipeline(
                    feature_columns,
                    {"hidden_layer_sizes": (128, 64), "alpha": 5e-4, "learning_rate_init": 5e-4},
                ),
                {"hidden_layer_sizes": (128, 64), "alpha": 5e-4, "learning_rate_init": 5e-4},
            ),
        ],
    }


def extract_xy(df: pd.DataFrame, feature_columns: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    return df.loc[:, feature_columns].copy(), df[TARGET_COLUMN].astype(int).to_numpy()


def build_prediction_frame(
    df: pd.DataFrame,
    predicted_probabilities: np.ndarray,
) -> pd.DataFrame:
    probabilities = clip_probabilities(predicted_probabilities)
    prediction_df = df.loc[:, [column for column in IDENTIFIER_COLUMNS if column in df.columns]].copy()
    prediction_df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int).to_numpy()
    prediction_df["pred_label"] = (probabilities >= 0.5).astype(int)
    prediction_df["pred_prob_win"] = probabilities
    prediction_df["uncertainty_entropy"] = predictive_entropy(probabilities)
    prediction_df["confidence"] = confidence_from_probability(probabilities)

    if ((prediction_df["pred_prob_win"] < 0.0) | (prediction_df["pred_prob_win"] > 1.0)).any():
        raise RuntimeError("Predicted probabilities must stay within [0, 1].")
    if (prediction_df["uncertainty_entropy"] < 0.0).any():
        raise RuntimeError("Predictive entropy must be nonnegative.")
    if len(prediction_df) != len(df):
        raise RuntimeError("Prediction output row count does not match input row count.")
    return prediction_df


def save_pickle(obj: Any, path: Path) -> None:
    with path.open("wb") as file:
        pickle.dump(obj, file)


def load_pickle(path: Path) -> Any:
    with path.open("rb") as file:
        return pickle.load(file)


def save_calibration_report(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str,
    split_name: str,
) -> Path:
    calibration = build_calibration_frame(y_true=y_true, y_prob=y_prob, n_bins=10)
    output_path = CALIBRATION_DIR / f"{model_name}_{split_name}_calibration.csv"
    calibration.to_csv(output_path, index=False)
    return output_path


def dataframe_to_text_block(df: pd.DataFrame) -> str:
    """Render a dataframe as a fenced text block without extra dependencies."""
    if df.empty:
        return "```text\n<empty>\n```"
    return f"```text\n{df.to_string(index=False)}\n```"
