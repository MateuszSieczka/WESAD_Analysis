"""Shared feature loading and NaN filtering for ML and fuzzy runs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from paths import FEATURES_PATH
from shared_config import Feature, MetaCol


@dataclass(frozen=True)
class CleaningResult:
    """Cleaned feature table plus a per-subject cleaning report."""

    clean_df: pd.DataFrame
    report: list[dict[str, object]]


@dataclass(frozen=True)
class SubjectCleaningReport:
    """Cleaning counts for one subject before conversion to a CSV row."""

    test_subject_id: int
    n_rows: int
    n_clean: int
    n_dropped: int
    pct_dropped: float
    nan_counts: Mapping[str, int]

    def to_record(self, metadata: Mapping[str, object]) -> dict[str, object]:
        """Merge cleaning counts with experiment metadata for export."""
        record = dict(metadata)
        record.update({
            "test_subject_id": self.test_subject_id,
            "n_rows": self.n_rows,
            "n_clean": self.n_clean,
            "n_dropped": self.n_dropped,
            "pct_dropped": self.pct_dropped,
        })
        for column_name, count in self.nan_counts.items():
            record[f"nan_{column_name}"] = int(count)
        return record


def feature_columns(features: Iterable[Feature]) -> list[str]:
    """Convert typed feature names to DataFrame column names."""
    return [feature.value for feature in features]


def load_features(path: str | Path = FEATURES_PATH) -> pd.DataFrame:
    """Load the extracted WESAD feature table."""
    return pd.read_csv(path)


def clean_for_features(
    df: pd.DataFrame,
    features: list[Feature],
    *,
    metadata: Mapping[str, object] | None = None,
) -> CleaningResult:
    """Drop rows that cannot be evaluated for the selected feature set."""
    metadata = metadata or {}
    feature_cols = feature_columns(features)
    label_col = MetaCol.LABEL_NAME.value
    subject_col = MetaCol.SUBJECT_ID.value
    essential_cols = feature_cols + [label_col, subject_col]

    # Fail early when a feature set does not match the loaded CSV schema.
    missing_cols = [col for col in essential_cols if col not in df.columns]
    if missing_cols:
        raise KeyError(f"Missing required columns: {missing_cols}")

    # The same mask is used by ML and fuzzy, which keeps comparisons fair.
    keep_mask = df[essential_cols].notna().all(axis=1)
    clean_df = df.loc[keep_mask].copy()

    rows: list[dict[str, object]] = []
    for subject_id, subject_df in df.groupby(subject_col, sort=True):
        subject_id_int = int(str(subject_id))
        subject_keep = keep_mask.loc[subject_df.index]
        nan_counts = {column_name: int(subject_df[column_name].isna().sum()) for column_name in feature_cols}
        report = SubjectCleaningReport(
            test_subject_id=subject_id_int,
            n_rows=int(len(subject_df)),
            n_clean=int(subject_keep.sum()),
            n_dropped=int((~subject_keep).sum()),
            pct_dropped=round(float((~subject_keep).mean()), 6) if len(subject_df) else 0.0,
            nan_counts=nan_counts,
        )
        rows.append(report.to_record(metadata))

    return CleaningResult(clean_df=clean_df, report=rows)