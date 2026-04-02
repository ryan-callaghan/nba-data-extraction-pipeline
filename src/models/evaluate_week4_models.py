from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parent))
    from metrics import compute_classification_metrics
    from model_utils import (
        CALIBRATION_DIR,
        MODELS_DIR,
        PREDICTIONS_DIR,
        REPORTS_DIR,
        build_prediction_frame,
        dataframe_to_text_block,
        describe_split,
        ensure_output_directories,
        extract_xy,
        load_feature_splits,
        load_pickle,
        save_calibration_report,
        validate_split_order,
    )
else:
    from .metrics import compute_classification_metrics
    from .model_utils import (
        CALIBRATION_DIR,
        MODELS_DIR,
        PREDICTIONS_DIR,
        REPORTS_DIR,
        build_prediction_frame,
        dataframe_to_text_block,
        describe_split,
        ensure_output_directories,
        extract_xy,
        load_feature_splits,
        load_pickle,
        save_calibration_report,
        validate_split_order,
    )


def evaluate_artifact(model_path: Path, datasets) -> list[dict[str, object]]:
    artifact = load_pickle(model_path)
    model_name = str(artifact["model_name"])
    candidate_name = str(artifact["candidate_name"])
    feature_columns = list(artifact["feature_columns"])
    pipeline = artifact["pipeline"]

    results: list[dict[str, object]] = []
    for split_name, split_df in [("validation", datasets.val), ("test", datasets.test)]:
        x_split, y_split = extract_xy(split_df, feature_columns)
        split_prob = pipeline.predict_proba(x_split)[:, 1]
        split_pred = (split_prob >= 0.5).astype(int)
        metrics = compute_classification_metrics(y_split, split_prob, split_pred)

        prediction_df = build_prediction_frame(split_df, split_prob)
        prediction_path = PREDICTIONS_DIR / f"{model_name}_{split_name}_predictions.csv"
        prediction_df.to_csv(prediction_path, index=False)
        calibration_path = save_calibration_report(y_split, split_prob, model_name, split_name)

        print(
            f"Evaluated {model_name} ({candidate_name}) on {split_name}: "
            f"log_loss={metrics['log_loss']:.4f}, brier={metrics['brier_score']:.4f}, "
            f"accuracy={metrics['accuracy']:.4f}, roc_auc={metrics['roc_auc']:.4f}"
        )
        print(f"Saved predictions -> {prediction_path}")
        print(f"Saved calibration report -> {calibration_path}")

        results.append(
            {
                "model_name": model_name,
                "candidate_name": candidate_name,
                "split": split_name,
                **artifact["config"],
                **metrics,
            }
        )

    return results


def main() -> None:
    ensure_output_directories()
    datasets = load_feature_splits()
    describe_split("Train", datasets.train)
    describe_split("Validation", datasets.val)
    describe_split("Test", datasets.test)
    validate_split_order(datasets.train, datasets.val, datasets.test)

    model_paths = sorted(MODELS_DIR.glob("*_best.pkl"))
    if not model_paths:
        raise FileNotFoundError(
            f"No trained Week 4 model artifacts found in {MODELS_DIR}. Run train_week4_baselines.py first."
        )

    metrics_rows: list[dict[str, object]] = []
    for model_path in model_paths:
        metrics_rows.extend(evaluate_artifact(model_path, datasets))

    metrics_df = pd.DataFrame(metrics_rows).sort_values(["model_name", "split"], kind="stable")
    summary_csv_path = REPORTS_DIR / "model_metrics_summary.csv"
    metrics_df.to_csv(summary_csv_path, index=False)

    summary_md_path = REPORTS_DIR / "model_metrics_summary.md"
    with summary_md_path.open("w", encoding="utf-8") as file:
        file.write("# Week 4 Baseline Evaluation Summary\n\n")
        file.write(dataframe_to_text_block(metrics_df))

    print(f"Saved refreshed metrics summary CSV -> {summary_csv_path}")
    print(f"Saved refreshed metrics summary Markdown -> {summary_md_path}")
    print(f"Calibration reports directory -> {CALIBRATION_DIR}")


if __name__ == "__main__":
    main()
