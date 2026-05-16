"""Run all ML experiments and export report-ready artifacts."""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from datetime import UTC, datetime

import pandas as pd

from evaluation_data import load_features
from ml.ml_config import MODEL_REGISTRY
from ml.ml_engine import evaluate_loso
from paths import (
    ML_CLEANING_PATH,
    ML_CONFUSION_PATH,
    ML_FEATURE_IMPORTANCE_PATH,
    ML_MODEL_PARAMS_PATH,
    ML_PER_SUBJECT_PATH,
    ML_PREDICTIONS_PATH,
    ML_SUMMARY_PATH,
    ensure_result_dirs,
)
from shared_config import ATTR_SETS


@dataclass
class MLRunArtifacts:
    """Concatenated tables produced by every ML configuration in one run."""

    summary: pd.DataFrame
    per_subject: pd.DataFrame
    predictions: pd.DataFrame
    confusion: pd.DataFrame
    cleaning: pd.DataFrame
    feature_importance: pd.DataFrame


def run_all(df: pd.DataFrame, *, run_id: str | None = None) -> MLRunArtifacts:
    """Run every (feature subset x model) configuration with LOSO."""
    run_id = run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    # Grid axis: three feature sets crossed with three model types.
    configs = list(itertools.product(ATTR_SETS.items(), MODEL_REGISTRY.items()))

    print(f"{'-' * 70}")
    print(f"WESAD ML Classifier - Grid Search ({len(configs)} configs x LOSO)")
    print(f"run_id: {run_id}")
    print(f"{'-' * 70}\n")

    summaries: list[dict[str, object]] = []
    per_subject: list[dict[str, object]] = []
    predictions: list[dict[str, object]] = []
    confusion: list[dict[str, object]] = []
    cleaning: list[dict[str, object]] = []
    feature_importance: list[dict[str, object]] = []

    for idx, ((n_attrs, features), (model_name, estimator)) in enumerate(configs, 1):
        # One config_id becomes one row in ml_summary.csv.
        config_id = f"ml_{model_name}_{n_attrs}attrs"
        artifacts = evaluate_loso(
            df,
            features,
            estimator,
            run_id=run_id,
            config_id=config_id,
            n_attrs=n_attrs,
            model_name=model_name,
            feature_set_name=f"{n_attrs}_attrs",
        )

        summaries.append(artifacts.summary)
        per_subject.extend(artifacts.per_subject)
        predictions.extend(artifacts.predictions)
        confusion.extend(artifacts.confusion)
        cleaning.extend(artifacts.cleaning)
        feature_importance.extend(artifacts.diagnostics.feature_importance)

        print(
            f"  [{idx:>2}/{len(configs)}]"
            f"  attrs={n_attrs}"
            f"  model={model_name:<22s}"
            f"  acc={artifacts.summary['accuracy']:.4f}"
            f"  f1={artifacts.summary['f1_macro']:.4f}"
            f"  inf={artifacts.summary['time_ms']:.3f}ms"
        )

    return MLRunArtifacts(
        summary=pd.DataFrame(summaries),
        per_subject=pd.DataFrame(per_subject),
        predictions=pd.DataFrame(predictions),
        confusion=pd.DataFrame(confusion),
        cleaning=pd.DataFrame(cleaning),
        feature_importance=pd.DataFrame(feature_importance),
    )


def export_artifacts(artifacts: MLRunArtifacts) -> None:
    """Save all ML result tables and model parameters to results/ml."""
    ensure_result_dirs()
    artifacts.summary.to_csv(ML_SUMMARY_PATH, index=False)
    artifacts.per_subject.to_csv(ML_PER_SUBJECT_PATH, index=False)
    artifacts.predictions.to_csv(ML_PREDICTIONS_PATH, index=False)
    artifacts.confusion.to_csv(ML_CONFUSION_PATH, index=False)
    artifacts.cleaning.to_csv(ML_CLEANING_PATH, index=False)
    artifacts.feature_importance.to_csv(ML_FEATURE_IMPORTANCE_PATH, index=False)

    # Store exact sklearn hyperparameters for reproducibility.
    model_params = {name: estimator.get_params(deep=True) for name, estimator in MODEL_REGISTRY.items()}
    with open(ML_MODEL_PARAMS_PATH, "w", encoding="utf-8") as file:
        json.dump(model_params, file, indent=2, default=str)

    print(f"\nSaved ML artifacts -> {ML_SUMMARY_PATH.parent}")


if __name__ == "__main__":
    df = load_features()
    artifacts = run_all(df)
    export_artifacts(artifacts)

    print("\nTop 5 by macro F1:")
    print(artifacts.summary.nlargest(5, "f1_macro").to_string(index=False))
