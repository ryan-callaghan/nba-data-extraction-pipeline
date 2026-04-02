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
        TARGET_COLUMN,
        build_prediction_frame,
        describe_split,
        ensure_output_directories,
        extract_xy,
        get_model_candidates,
        infer_feature_spec,
        dataframe_to_text_block,
        load_feature_splits,
        save_calibration_report,
        save_pickle,
        validate_split_order,
    )
else:
    from .metrics import compute_classification_metrics
    from .model_utils import (
        CALIBRATION_DIR,
        MODELS_DIR,
        PREDICTIONS_DIR,
        REPORTS_DIR,
        TARGET_COLUMN,
        build_prediction_frame,
        describe_split,
        ensure_output_directories,
        extract_xy,
        get_model_candidates,
        infer_feature_spec,
        dataframe_to_text_block,
        load_feature_splits,
        save_calibration_report,
        save_pickle,
        validate_split_order,
    )


def select_best_model(metric_rows: pd.DataFrame) -> pd.DataFrame:
    validation_rows = metric_rows[metric_rows["split"] == "validation"].copy()
    return validation_rows.sort_values(
        by=["log_loss", "brier_score", "roc_auc"],
        ascending=[True, True, False],
        kind="stable",
    )


def main() -> None:
    ensure_output_directories()
    print("Week 4 baseline training started.")
    print("Preprocessing will be fit on train only; validation and test will be transformed without refit.")

    datasets = load_feature_splits()
    describe_split("Train", datasets.train)
    describe_split("Validation", datasets.val)
    describe_split("Test", datasets.test)
    validate_split_order(datasets.train, datasets.val, datasets.test)

    feature_spec = infer_feature_spec(datasets.train, datasets.val, datasets.test)
    train_x, train_y = extract_xy(datasets.train, feature_spec.feature_columns)
    val_x, val_y = extract_xy(datasets.val, feature_spec.feature_columns)
    test_x, test_y = extract_xy(datasets.test, feature_spec.feature_columns)

    candidate_models = get_model_candidates(feature_spec.feature_columns)
    metrics_rows: list[dict[str, object]] = []
    trained_model_paths: list[Path] = []

    for model_name, candidates in candidate_models.items():
        print(f"Training candidate set for {model_name}...")
        best_validation_row: dict[str, object] | None = None
        best_artifact: dict[str, object] | None = None

        for candidate_name, pipeline, config in candidates:
            print(f"  Fitting {candidate_name} with config={config}")
            pipeline.fit(train_x, train_y)

            val_prob = pipeline.predict_proba(val_x)[:, 1]
            val_pred = (val_prob >= 0.5).astype(int)
            val_metrics = compute_classification_metrics(val_y, val_prob, val_pred)
            metrics_rows.append(
                {
                    "model_name": model_name,
                    "candidate_name": candidate_name,
                    "split": "validation",
                    "selected_for_test": 0,
                    **config,
                    **val_metrics,
                }
            )
            print(
                f"  Validation metrics for {candidate_name}: "
                f"log_loss={val_metrics['log_loss']:.4f}, "
                f"brier={val_metrics['brier_score']:.4f}, "
                f"accuracy={val_metrics['accuracy']:.4f}, "
                f"roc_auc={val_metrics['roc_auc']:.4f}"
            )

            current_row = {"candidate_name": candidate_name, **config, **val_metrics}
            if best_validation_row is None or (
                current_row["log_loss"],
                current_row["brier_score"],
                -current_row["roc_auc"],
            ) < (
                best_validation_row["log_loss"],
                best_validation_row["brier_score"],
                -best_validation_row["roc_auc"],
            ):
                best_validation_row = current_row
                best_artifact = {
                    "model_name": model_name,
                    "candidate_name": candidate_name,
                    "pipeline": pipeline,
                    "feature_columns": feature_spec.feature_columns,
                    "excluded_columns": feature_spec.excluded_columns,
                    "categorical_columns": feature_spec.categorical_columns,
                    "skipped_norm_columns": feature_spec.skipped_norm_columns,
                    "config": config,
                    "validation_metrics": val_metrics,
                }

        if best_artifact is None or best_validation_row is None:
            raise RuntimeError(f"No trained artifact was produced for {model_name}.")

        model_path = MODELS_DIR / f"{model_name}_best.pkl"
        save_pickle(best_artifact, model_path)
        trained_model_paths.append(model_path)
        print(f"Selected {best_artifact['candidate_name']} as best {model_name} baseline -> {model_path}")

        best_pipeline = best_artifact["pipeline"]
        for split_name, split_x, split_y, split_df in [
            ("validation", val_x, val_y, datasets.val),
            ("test", test_x, test_y, datasets.test),
        ]:
            split_prob = best_pipeline.predict_proba(split_x)[:, 1]
            split_pred = (split_prob >= 0.5).astype(int)
            split_metrics = compute_classification_metrics(split_y, split_prob, split_pred)
            metrics_rows.append(
                {
                    "model_name": model_name,
                    "candidate_name": best_artifact["candidate_name"],
                    "split": split_name,
                    "selected_for_test": 1,
                    **best_artifact["config"],
                    **split_metrics,
                }
            )

            predictions = build_prediction_frame(split_df, split_prob)
            prediction_path = PREDICTIONS_DIR / f"{model_name}_{split_name}_predictions.csv"
            predictions.to_csv(prediction_path, index=False)
            calibration_path = save_calibration_report(split_y, split_prob, model_name, split_name)
            print(
                f"Saved {model_name} {split_name} predictions: shape={predictions.shape} -> {prediction_path}"
            )
            print(f"Saved {model_name} {split_name} calibration report -> {calibration_path}")

    metrics_df = pd.DataFrame(metrics_rows)
    summary_csv_path = REPORTS_DIR / "model_metrics_summary.csv"
    metrics_df.to_csv(summary_csv_path, index=False)

    ranked_validation = select_best_model(metrics_df)
    if ranked_validation.empty:
        raise RuntimeError("Validation metrics summary is empty.")

    best_model_name = str(ranked_validation.iloc[0]["model_name"])
    best_candidate_name = str(ranked_validation.iloc[0]["candidate_name"])
    best_model_summary = (
        f"Best baseline by validation log loss: {best_model_name} ({best_candidate_name})"
    )
    summary_md_path = REPORTS_DIR / "model_metrics_summary.md"
    with summary_md_path.open("w", encoding="utf-8") as file:
        file.write("# Week 4 Baseline Model Summary\n\n")
        file.write("Validation ranking is based on log loss, then Brier score, then ROC-AUC.\n\n")
        file.write(f"{best_model_summary}\n\n")
        file.write("## Validation Ranking\n\n")
        file.write(dataframe_to_text_block(ranked_validation))
        file.write("\n\n## Full Metrics\n\n")
        file.write(
            dataframe_to_text_block(
                metrics_df.sort_values(["model_name", "split", "selected_for_test"], kind="stable")
            )
        )

    print(best_model_summary)
    print(f"Saved metrics summary CSV -> {summary_csv_path}")
    print(f"Saved metrics summary Markdown -> {summary_md_path}")
    print(f"Saved model artifacts -> {trained_model_paths}")
    print(f"Calibration reports directory -> {CALIBRATION_DIR}")


if __name__ == "__main__":
    main()
