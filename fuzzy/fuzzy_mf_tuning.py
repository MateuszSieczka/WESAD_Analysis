"""Data-driven membership-function centre estimation for WESAD fuzzy models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fuzzy.fuzzy_config import CLASSES, MF_LABELS
from shared_config import Feature, MetaCol, Mood


def compute_mf_centers(
    train_df: pd.DataFrame,
    features: list[Feature],
    n_mf: int,
) -> dict[Feature, np.ndarray]:
    """Estimate n_mf MF centre positions per feature from train_df."""
    return _quantile_centers(train_df, features, n_mf)


def compute_class_centroids(
    train_df: pd.DataFrame,
    features: list[Feature],
) -> dict[Mood, dict[Feature, float]]:
    """Compute per-class mean feature vectors from train_df."""
    centroids: dict[Mood, dict[Feature, float]] = {}
    for cls in CLASSES:
        subset = train_df[train_df[MetaCol.LABEL_NAME.value] == cls.value]
        if len(subset) == 0:
            centroids[cls] = {feature: 0.0 for feature in features}
        else:
            centroids[cls] = {feature: float(subset[feature.value].mean()) for feature in features}
    return centroids


def mf_center_rows(
    centers: dict[Feature, np.ndarray] | None,
    *,
    n_mf: int,
    metadata: dict[str, object],
) -> list[dict[str, object]]:
    """Convert MF centers into report rows for CSV export."""
    if centers is None:
        return []

    labels = MF_LABELS[n_mf]
    rows: list[dict[str, object]] = []
    for feature, values in centers.items():
        for idx, center in enumerate(values):
            row = dict(metadata)
            row.update({
                "feature": feature.value,
                "mf_index": int(idx),
                "mf_level": labels[idx].value,
                "center": float(center),
            })
            rows.append(row)
    return rows


def _quantile_centers(
    train_df: pd.DataFrame,
    features: list[Feature],
    n_mf: int,
) -> dict[Feature, np.ndarray]:
    """Return monotone percentile centers for every selected feature."""
    percentiles = np.linspace(0.0, 100.0, n_mf)
    centers: dict[Feature, np.ndarray] = {}
    for feature in features:
        values = train_df[feature.value].dropna().to_numpy(dtype=float)
        raw = np.percentile(values, percentiles) if len(values) else np.zeros(n_mf)
        centers[feature] = _enforce_monotone(raw)
    return centers


def _enforce_monotone(arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Ensure an array is strictly increasing for MF parameter generation."""
    arr = arr.copy().astype(float)
    for idx in range(1, len(arr)):
        if arr[idx] <= arr[idx - 1]:
            # Equal quantiles can occur in flat signals; tiny spacing keeps MF parameters valid.
            arr[idx] = arr[idx - 1] + eps
    return arr