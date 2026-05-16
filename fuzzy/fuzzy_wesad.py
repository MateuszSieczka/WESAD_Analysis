"""Run all fuzzy experiments and export report-ready artifacts."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from datetime import UTC, datetime

import pandas as pd

from evaluation_data import load_features
from fuzzy.fuzzy_config import MF_COUNTS, MF_TYPES, USE_CENTROID_FALLBACK, USE_DATA_DRIVEN_MF, USE_GA_WEIGHTS
from fuzzy.fuzzy_engine import evaluate_loso
from paths import (
    FUZZY_CLEANING_PATH,
    FUZZY_CONFUSION_PATH,
    FUZZY_GA_WEIGHTS_BY_FOLD_PATH,
    FUZZY_GA_WEIGHTS_SUMMARY_PATH,
    FUZZY_MF_CENTERS_BY_FOLD_PATH,
    FUZZY_PER_SUBJECT_PATH,
    FUZZY_PREDICTIONS_PATH,
    FUZZY_SUMMARY_PATH,
    ensure_result_dirs,
)
from shared_config import ATTR_SETS


@dataclass
class FuzzyRunArtifacts:
    """Concatenated tables produced by every fuzzy configuration in one run."""

    summary: pd.DataFrame
    per_subject: pd.DataFrame
    predictions: pd.DataFrame
    confusion: pd.DataFrame
    cleaning: pd.DataFrame
    ga_weights: pd.DataFrame
    ga_weights_summary: pd.DataFrame
    mf_centers: pd.DataFrame


def run_all(df: pd.DataFrame) -> FuzzyRunArtifacts:
    """Run every (attrs x n_mf x mf_type) configuration with LOSO."""
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    # Grid axis: feature set x MF count x MF shape.
    configs = list(itertools.product(ATTR_SETS.items(), MF_COUNTS, MF_TYPES))

    print(f"{'-' * 70}")
    print(f"WESAD Fuzzy Classifier - Grid Search ({len(configs)} configs x LOSO)")
    print(f"run_id: {run_id}")
    print(
        f"data_driven_mf   : {USE_DATA_DRIVEN_MF}\n"
        f"centroid_fallback: {USE_CENTROID_FALLBACK}\n"
        f"ga_weights       : {USE_GA_WEIGHTS}"
    )
    print(f"{'-' * 70}\n")

    summaries: list[dict[str, object]] = []
    per_subject: list[dict[str, object]] = []
    predictions: list[dict[str, object]] = []
    confusion: list[dict[str, object]] = []
    cleaning: list[dict[str, object]] = []
    ga_weights: list[dict[str, object]] = []
    mf_centers: list[dict[str, object]] = []

    for idx, ((n_attrs, features), n_mf, mf_type) in enumerate(configs, 1):
        # One config_id becomes one row in fuzzy_summary.csv.
        config_id = f"fuzzy_{mf_type.value}_{n_mf}mf_{n_attrs}attrs"
        artifacts = evaluate_loso(
            df,
            features,
            n_mf,
            mf_type,
            run_id=run_id,
            config_id=config_id,
            n_attrs=n_attrs,
            feature_set_name=f"{n_attrs}_attrs",
        )

        summaries.append(artifacts.summary)
        per_subject.extend(artifacts.per_subject)
        predictions.extend(artifacts.predictions)
        confusion.extend(artifacts.confusion)
        cleaning.extend(artifacts.cleaning)
        ga_weights.extend(artifacts.diagnostics.ga_weights)
        mf_centers.extend(artifacts.diagnostics.mf_centers)

        print(
            f"  [{idx:>2}/{len(configs)}]"
            f"  attrs={n_attrs}  mf={n_mf}  type={mf_type.value:<8s}"
            f"  acc={artifacts.summary['accuracy']:.4f}"
            f"  f1={artifacts.summary['f1_macro']:.4f}"
            f"  inf={artifacts.summary['time_ms']:.3f}ms"
            f"  fallback={artifacts.summary['fallback_rate']:.3f}"
        )

    ga_weights_df = pd.DataFrame(ga_weights)
    return FuzzyRunArtifacts(
        summary=pd.DataFrame(summaries),
        per_subject=pd.DataFrame(per_subject),
        predictions=pd.DataFrame(predictions),
        confusion=pd.DataFrame(confusion),
        cleaning=pd.DataFrame(cleaning),
        ga_weights=ga_weights_df,
        ga_weights_summary=summarize_ga_weights(ga_weights_df),
        mf_centers=pd.DataFrame(mf_centers),
    )


def summarize_ga_weights(weights_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate optimized rule weights over LOSO folds."""
    if weights_df.empty:
        return pd.DataFrame()

    # Group by rule identity, then summarize its optimized weight across folds.
    group_cols = [
        "run_id",
        "config_id",
        "n_attrs",
        "n_mf",
        "mf_type",
        "rule_id",
        "rule_conditions",
        "rule_conditions_json",
        "rule_output",
        "template_weight",
    ]
    summary = (
        weights_df.groupby(group_cols, dropna=False)
        .agg(
            mean_optimized_weight=("optimized_weight", "mean"),
            std_optimized_weight=("optimized_weight", "std"),
            min_optimized_weight=("optimized_weight", "min"),
            max_optimized_weight=("optimized_weight", "max"),
            mean_weight_delta=("weight_delta", "mean"),
            std_weight_delta=("weight_delta", "std"),
            mean_ga_best_train_f1=("ga_best_train_f1", "mean"),
            n_folds=("optimized_weight", "count"),
        )
        .reset_index()
    )
    numeric_cols = summary.select_dtypes(include="number").columns
    summary[numeric_cols] = summary[numeric_cols].round(6)
    return summary


def export_artifacts(artifacts: FuzzyRunArtifacts) -> None:
    """Save all fuzzy result tables to results/fuzzy."""
    ensure_result_dirs()
    artifacts.summary.to_csv(FUZZY_SUMMARY_PATH, index=False)
    artifacts.per_subject.to_csv(FUZZY_PER_SUBJECT_PATH, index=False)
    artifacts.predictions.to_csv(FUZZY_PREDICTIONS_PATH, index=False)
    artifacts.confusion.to_csv(FUZZY_CONFUSION_PATH, index=False)
    artifacts.cleaning.to_csv(FUZZY_CLEANING_PATH, index=False)
    artifacts.ga_weights.to_csv(FUZZY_GA_WEIGHTS_BY_FOLD_PATH, index=False)
    artifacts.ga_weights_summary.to_csv(FUZZY_GA_WEIGHTS_SUMMARY_PATH, index=False)
    artifacts.mf_centers.to_csv(FUZZY_MF_CENTERS_BY_FOLD_PATH, index=False)
    print(f"\nSaved fuzzy artifacts -> {FUZZY_SUMMARY_PATH.parent}")


if __name__ == "__main__":
    df = load_features()
    artifacts = run_all(df)
    export_artifacts(artifacts)

    print("\nTop 5 by macro F1:")
    print(artifacts.summary.nlargest(5, "f1_macro").to_string(index=False))

    print("\nTop 5 by accuracy:")
    print(artifacts.summary.nlargest(5, "accuracy").to_string(index=False))
