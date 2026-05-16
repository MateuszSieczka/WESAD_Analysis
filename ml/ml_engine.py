"""
ML engine for WESAD mood recognition.

The evaluator uses Leave-One-Subject-Out (LOSO) validation and returns
standardized artifacts shared with the fuzzy pipeline.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone

from evaluation_data import clean_for_features, feature_columns
from evaluation_metrics import (
    EvaluationArtifacts,
    EvaluationDiagnostics,
    PredictionRecord,
    confusion_rows,
    merge_records,
    metrics_for_predictions,
    safe_mean,
    with_scope,
)
from shared_config import ArtifactScope, EvaluationConfig, Feature, MetaCol, Method


@dataclass(frozen=True)
class MLFoldMetadata:
    """LOSO fold metadata for one fitted ML estimator."""

    test_subject_id: int
    n_train: int
    n_test: int
    train_time_s: float
    time_ms: float

    def to_record(self, base_metadata: Mapping[str, object]) -> dict[str, object]:
        """Merge fold metadata with experiment metadata for export."""
        record = dict(base_metadata)
        record.update({
            "test_subject_id": self.test_subject_id,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "train_time_s": round(self.train_time_s, 6),
            "time_ms": round(self.time_ms, 6),
        })
        return record


def evaluate_loso(
    df: pd.DataFrame,
    features: list[Feature],
    estimator: BaseEstimator,
    *,
    run_id: str,
    config_id: str,
    n_attrs: int,
    model_name: str,
    feature_set_name: str,
) -> EvaluationArtifacts:
    """Run LOSO evaluation for a scikit-learn estimator."""
    feature_cols = feature_columns(features)
    label_col = MetaCol.LABEL_NAME.value
    subject_col = MetaCol.SUBJECT_ID.value
    window_col = MetaCol.WINDOW_ID.value
    base_meta = EvaluationConfig(
        run_id=run_id,
        method=Method.ML,
        config_id=config_id,
        n_attrs=n_attrs,
        feature_set_name=feature_set_name,
        features=features,
        extras={"model": model_name},
    ).to_record()

    cleaning = clean_for_features(df, features, metadata=base_meta)
    clean_df = cleaning.clean_df
    subjects = sorted(clean_df[subject_col].unique())

    all_y_true: list[str] = []
    all_y_pred: list[str] = []
    per_window_times: list[float] = []
    train_times: list[float] = []
    per_subject_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    confusion: list[dict[str, object]] = []
    feature_importance: list[dict[str, object]] = []

    for subject in subjects:
        # LOSO keeps all windows from the test subject out of training.
        test_mask = clean_df[subject_col] == subject
        train_df = clean_df[~test_mask]
        test_df = clean_df[test_mask]
        if test_df.empty:
            continue

        X_train = train_df[feature_cols].values
        y_train = train_df[label_col].values
        X_test = test_df[feature_cols].values
        y_test = test_df[label_col].astype(str).tolist()

        # Each fold receives a fresh estimator instance.
        fold_clf = clone(estimator)
        train_start = time.perf_counter()
        fold_clf.fit(X_train, y_train)
        train_elapsed = time.perf_counter() - train_start

        predict_start = time.perf_counter()
        predictions = fold_clf.predict(X_test).astype(str).tolist()
        predict_elapsed = time.perf_counter() - predict_start

        n_test = len(test_df)
        per_sample_time = predict_elapsed / n_test if n_test else 0.0
        per_window_times.extend([per_sample_time] * n_test)
        train_times.append(train_elapsed)
        all_y_true.extend(y_test)
        all_y_pred.extend(predictions)

        fold_metadata = MLFoldMetadata(
            test_subject_id=int(subject),
            n_train=int(len(train_df)),
            n_test=int(n_test),
            train_time_s=train_elapsed,
            time_ms=per_sample_time * 1000,
        ).to_record(base_meta)
        per_subject_rows.append(merge_records(fold_metadata, metrics_for_predictions(y_test, predictions)))
        confusion.extend(confusion_rows(y_test, predictions, metadata=with_scope(fold_metadata, ArtifactScope.SUBJECT.value)))
        feature_importance.extend(_feature_importance_rows(fold_clf, feature_cols, fold_metadata))

        for (row_index, row), pred in zip(test_df.iterrows(), predictions):
            prediction_record = PredictionRecord(
                test_subject_id=int(row[subject_col]),
                window_id=int(row[window_col]) if window_col in test_df.columns else int(row_index),
                true_label=str(row[label_col]),
                predicted_label=pred,
            )
            prediction_rows.append(prediction_record.to_record(base_meta))

    summary = merge_records(base_meta, metrics_for_predictions(all_y_true, all_y_pred), {
        "n_subjects": int(len(per_subject_rows)),
        "n_windows": int(len(all_y_true)),
        "n_clean_windows": int(len(clean_df)),
        "n_dropped_windows": int(len(df) - len(clean_df)),
        "train_time_s": round(float(np.sum(train_times)), 6),
        "time_ms": round(safe_mean(per_window_times) * 1000, 6),
    })
    confusion.extend(confusion_rows(all_y_true, all_y_pred, metadata=with_scope(base_meta, ArtifactScope.OVERALL.value)))

    return EvaluationArtifacts(
        summary=summary,
        per_subject=per_subject_rows,
        predictions=prediction_rows,
        confusion=confusion,
        cleaning=cleaning.report,
        diagnostics=EvaluationDiagnostics(feature_importance=feature_importance),
    )


def _feature_importance_rows(
    fitted_estimator: BaseEstimator,
    feature_cols: list[str],
    metadata: dict[str, object],
) -> list[dict[str, object]]:
    """Export model-specific importance values when the estimator exposes them."""
    # Tree models expose impurity-based feature importance.
    if hasattr(fitted_estimator, "feature_importances_"):
        values = fitted_estimator.feature_importances_
        rows: list[dict[str, object]] = []
        for feature, value in zip(feature_cols, values):
            row = dict(metadata)
            row.update({"importance_type": "feature_importance", "feature": feature, "value": float(value)})
            rows.append(row)
        return rows

    # Linear classifiers expose one coefficient vector per class.
    if hasattr(fitted_estimator, "coef_"):
        coefs = np.asarray(fitted_estimator.coef_)
        classes = fitted_estimator.classes_ if hasattr(fitted_estimator, "classes_") else ["coef"] * len(coefs)
        rows: list[dict[str, object]] = []
        for class_label, coef_row in zip(classes, coefs):
            for feature, value in zip(feature_cols, coef_row):
                row = dict(metadata)
                row.update({
                    "importance_type": "coefficient",
                    "class_label": str(class_label),
                    "feature": feature,
                    "value": float(value),
                })
                rows.append(row)
        return rows

    return []