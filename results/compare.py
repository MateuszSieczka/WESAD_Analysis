"""Generate report-ready comparisons between fuzzy and ML experiments."""

from __future__ import annotations

import json
from dataclasses import dataclass

import pandas as pd

from evaluation_metrics import summarize_per_subject
from paths import (
    FEATURE_METADATA_PATH,
    FUZZY_PER_SUBJECT_PATH,
    FUZZY_SUMMARY_PATH,
    HEAD_TO_HEAD_PATH,
    METHOD_RANKING_PATH,
    ML_PER_SUBJECT_PATH,
    ML_SUMMARY_PATH,
    PAPER_TABLES_PATH,
    PER_SUBJECT_DELTAS_PATH,
    STATISTICAL_SUMMARY_PATH,
    ensure_result_dirs,
)


@dataclass(frozen=True)
class HeadToHeadRow:
    """Best fuzzy-vs-ML matchup for one feature-set size."""

    n_attrs: int
    fuzzy_config_id: str
    fuzzy_accuracy: float
    fuzzy_f1_macro: float
    fuzzy_f1_weighted: float
    fuzzy_time_ms: float
    fuzzy_fallback_rate: float
    ml_config_id: str
    ml_model: str
    ml_accuracy: float
    ml_f1_macro: float
    ml_f1_weighted: float
    ml_time_ms: float

    def to_record(self) -> dict[str, object]:
        """Convert the matchup to a flat comparison row."""
        return {
            "n_attrs": self.n_attrs,
            "fuzzy_config_id": self.fuzzy_config_id,
            "fuzzy_accuracy": self.fuzzy_accuracy,
            "fuzzy_f1_macro": self.fuzzy_f1_macro,
            "fuzzy_f1_weighted": self.fuzzy_f1_weighted,
            "fuzzy_time_ms": self.fuzzy_time_ms,
            "fuzzy_fallback_rate": self.fuzzy_fallback_rate,
            "ml_config_id": self.ml_config_id,
            "ml_model": self.ml_model,
            "ml_accuracy": self.ml_accuracy,
            "ml_f1_macro": self.ml_f1_macro,
            "ml_f1_weighted": self.ml_f1_weighted,
            "ml_time_ms": self.ml_time_ms,
            "delta_f1_macro_ml_minus_fuzzy": round(self.ml_f1_macro - self.fuzzy_f1_macro, 6),
            "delta_accuracy_ml_minus_fuzzy": round(self.ml_accuracy - self.fuzzy_accuracy, 6),
        }


def load_results() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load summary and LOSO fold tables from both pipelines."""
    fuzzy_summary = pd.read_csv(FUZZY_SUMMARY_PATH)
    ml_summary = pd.read_csv(ML_SUMMARY_PATH)
    fuzzy_per_subject = pd.read_csv(FUZZY_PER_SUBJECT_PATH)
    ml_per_subject = pd.read_csv(ML_PER_SUBJECT_PATH)
    return fuzzy_summary, ml_summary, fuzzy_per_subject, ml_per_subject


def build_method_ranking(fuzzy_summary: pd.DataFrame, ml_summary: pd.DataFrame) -> pd.DataFrame:
    """Rank every fuzzy and ML configuration by macro F1, accuracy, and speed."""
    common_cols = sorted(set(fuzzy_summary.columns) | set(ml_summary.columns))
    fuzzy_aligned = fuzzy_summary.reindex(columns=common_cols)
    ml_aligned = ml_summary.reindex(columns=common_cols)
    combined = pd.concat([fuzzy_aligned, ml_aligned], ignore_index=True)
    return combined.sort_values(["f1_macro", "accuracy", "time_ms"], ascending=[False, False, True]).reset_index(drop=True)


def build_head_to_head(fuzzy_summary: pd.DataFrame, ml_summary: pd.DataFrame) -> pd.DataFrame:
    """Compare the best fuzzy and ML configuration for each feature count."""
    rows: list[dict[str, object]] = []
    common_feature_counts = sorted(set(fuzzy_summary["n_attrs"]) & set(ml_summary["n_attrs"]))

    for n_attrs in common_feature_counts:
        fuzzy_candidates = fuzzy_summary[fuzzy_summary["n_attrs"] == n_attrs]
        ml_candidates = ml_summary[ml_summary["n_attrs"] == n_attrs]
        fuzzy_best = fuzzy_candidates.nlargest(1, "f1_macro").iloc[0]
        ml_best = ml_candidates.nlargest(1, "f1_macro").iloc[0]

        fuzzy_f1 = float(fuzzy_best["f1_macro"])
        ml_f1 = float(ml_best["f1_macro"])
        fuzzy_accuracy = float(fuzzy_best["accuracy"])
        ml_accuracy = float(ml_best["accuracy"])
        fuzzy_fallback_rate = _optional_float(fuzzy_best, "fallback_rate", default=0.0)
        ml_model = _optional_string(ml_best, "model")

        row = HeadToHeadRow(
            n_attrs=int(n_attrs),
            fuzzy_config_id=str(fuzzy_best["config_id"]),
            fuzzy_accuracy=fuzzy_accuracy,
            fuzzy_f1_macro=fuzzy_f1,
            fuzzy_f1_weighted=float(fuzzy_best["f1_weighted"]),
            fuzzy_time_ms=float(fuzzy_best["time_ms"]),
            fuzzy_fallback_rate=fuzzy_fallback_rate,
            ml_config_id=str(ml_best["config_id"]),
            ml_model=ml_model,
            ml_accuracy=ml_accuracy,
            ml_f1_macro=ml_f1,
            ml_f1_weighted=float(ml_best["f1_weighted"]),
            ml_time_ms=float(ml_best["time_ms"]),
        )
        rows.append(row.to_record())

    return pd.DataFrame(rows)


def build_per_subject_deltas(
    head_to_head: pd.DataFrame,
    fuzzy_per_subject: pd.DataFrame,
    ml_per_subject: pd.DataFrame,
) -> pd.DataFrame:
    """Compute per-subject ML-minus-fuzzy deltas for each head-to-head pair."""
    rows: list[pd.DataFrame] = []
    for _, matchup in head_to_head.iterrows():
        fuzzy_config_id = str(matchup["fuzzy_config_id"])
        ml_config_id = str(matchup["ml_config_id"])
        fuzzy_rows = fuzzy_per_subject[fuzzy_per_subject["config_id"] == fuzzy_config_id]
        ml_rows = ml_per_subject[ml_per_subject["config_id"] == ml_config_id]
        merged = fuzzy_rows.merge(
            ml_rows,
            on="test_subject_id",
            suffixes=("_fuzzy", "_ml"),
        )
        if merged.empty:
            continue

        delta_rows = pd.DataFrame({
            "n_attrs": int(matchup["n_attrs"]),
            "test_subject_id": merged["test_subject_id"],
            "fuzzy_config_id": fuzzy_config_id,
            "ml_config_id": ml_config_id,
            "fuzzy_accuracy": merged["accuracy_fuzzy"],
            "ml_accuracy": merged["accuracy_ml"],
            "fuzzy_f1_macro": merged["f1_macro_fuzzy"],
            "ml_f1_macro": merged["f1_macro_ml"],
            "delta_accuracy_ml_minus_fuzzy": merged["accuracy_ml"] - merged["accuracy_fuzzy"],
            "delta_f1_macro_ml_minus_fuzzy": merged["f1_macro_ml"] - merged["f1_macro_fuzzy"],
        })
        rows.append(delta_rows)

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def build_statistical_summary(fuzzy_per_subject: pd.DataFrame, ml_per_subject: pd.DataFrame) -> pd.DataFrame:
    """Aggregate LOSO metrics into mean, standard deviation, and 95% CI."""
    combined = pd.concat([fuzzy_per_subject, ml_per_subject], ignore_index=True)
    rows = summarize_per_subject(combined.to_dict("records"), group_cols=["method", "config_id", "n_attrs"])
    return pd.DataFrame(rows)


def export_paper_tables(
    head_to_head: pd.DataFrame,
    method_ranking: pd.DataFrame,
    statistical_summary: pd.DataFrame,
) -> None:
    """Write compact JSON tables that can be copied into a report."""
    dataset_metadata: dict[str, object] = {}
    if FEATURE_METADATA_PATH.exists():
        with open(FEATURE_METADATA_PATH, "r", encoding="utf-8") as file:
            dataset_metadata = json.load(file)

    payload = {
        "dataset": dataset_metadata,
        "head_to_head_by_feature_set": json.loads(head_to_head.to_json(orient="records")),
        "top_10_methods": json.loads(method_ranking.head(10).to_json(orient="records")),
        "statistical_summary": json.loads(statistical_summary.to_json(orient="records")),
    }
    with open(PAPER_TABLES_PATH, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def main() -> None:
    """Build all comparison artifacts from previously generated results."""
    ensure_result_dirs()
    fuzzy_summary, ml_summary, fuzzy_per_subject, ml_per_subject = load_results()

    method_ranking = build_method_ranking(fuzzy_summary, ml_summary)
    head_to_head = build_head_to_head(fuzzy_summary, ml_summary)
    per_subject_deltas = build_per_subject_deltas(head_to_head, fuzzy_per_subject, ml_per_subject)
    statistical_summary = build_statistical_summary(fuzzy_per_subject, ml_per_subject)

    method_ranking.to_csv(METHOD_RANKING_PATH, index=False)
    head_to_head.to_csv(HEAD_TO_HEAD_PATH, index=False)
    per_subject_deltas.to_csv(PER_SUBJECT_DELTAS_PATH, index=False)
    statistical_summary.to_csv(STATISTICAL_SUMMARY_PATH, index=False)
    export_paper_tables(head_to_head, method_ranking, statistical_summary)

    print(f"Saved comparison artifacts -> {HEAD_TO_HEAD_PATH.parent}")
    print("\nHead-to-head by feature set:")
    print(head_to_head.to_string(index=False))
    print("\nTop 10 methods:")
    print(method_ranking.head(10)[["method", "config_id", "n_attrs", "accuracy", "f1_macro", "time_ms"]].to_string(index=False))


def _optional_float(row: pd.Series, column: str, *, default: float) -> float:
    """Read an optional numeric value from a pandas row."""
    if column not in row.index or pd.isna(row[column]):
        return default
    return float(row[column])


def _optional_string(row: pd.Series, column: str) -> str:
    """Read an optional string value from a pandas row."""
    if column not in row.index or pd.isna(row[column]):
        return ""
    return str(row[column])


if __name__ == "__main__":
    main()