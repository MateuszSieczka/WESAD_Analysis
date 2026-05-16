"""
WESAD wrist feature extraction.

Reads all S*.pkl files from data/, extracts wrist-signal features in 60 s
windows with 30 s step, applies per-subject z-score normalization, and writes
the feature table plus a per-subject data-quality report.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import linregress

from paths import DATA_DIR, FEATURE_METADATA_PATH, FEATURE_QUALITY_PATH, FEATURES_PATH, ZSCORE_STATS_PATH, ensure_result_dirs
from shared_config import MODEL_FEATURES


# Raw WESAD sampling rates in Hz for every signal we read.
FS_BVP, FS_EDA, FS_TEMP, FS_LABEL = 64, 4, 4, 700

# Sliding-window settings shared by all extracted signals.
WIN_SEC, STEP_SEC = 60, 30

# Only these WESAD conditions are evaluated downstream.
LABEL_MAP = {1: "baseline", 2: "stress", 3: "amusement"}


@dataclass(frozen=True)
class SubjectSignalMetadata:
    """Signal lengths and extraction counts for one WESAD subject."""

    subject_id: int
    source_file: str
    label_samples: int
    bvp_samples: int
    eda_samples: int
    temp_samples: int
    label_duration_s: float
    bvp_duration_s: float
    eda_duration_s: float
    temp_duration_s: float
    valid_windows: int
    skipped_unlabelled_windows: int

    def to_record(self) -> dict[str, object]:
        """Convert subject signal metadata to a pandas-friendly record."""
        return asdict(self)


@dataclass(frozen=True)
class WindowFeatures:
    """Physiological features extracted from one labelled time window."""

    hr_mean: float
    hrv_rmssd: float
    hrv_sdnn: float
    eda_mean: float
    eda_std: float
    eda_scr_count: int
    temp_mean: float
    temp_slope: float
    label: int
    label_name: str
    majority_label_fraction: float

    def to_record(self) -> dict[str, object]:
        """Convert the typed feature object to a pandas-friendly record."""
        return asdict(self)


def compute_ibi(bvp: np.ndarray) -> np.ndarray:
    """Inter-beat intervals in seconds from BVP peak detection."""
    bvp = bvp.flatten()
    peaks, _ = find_peaks(
        bvp,
        distance=int(0.4 * FS_BVP),
        height=np.mean(bvp) + 0.25 * np.std(bvp),
    )
    return np.diff(peaks) / FS_BVP if len(peaks) >= 2 else np.array([])


def count_scr_peaks(eda: np.ndarray) -> int:
    """Number of phasic EDA responses (SCR events)."""
    eda = eda.flatten()
    kernel = np.ones(int(2 * FS_EDA)) / int(2 * FS_EDA)
    smoothed = np.convolve(eda, kernel, mode="same")
    peaks, _ = find_peaks(smoothed, distance=int(FS_EDA), prominence=0.02)
    return int(len(peaks))


def extract_features(
    bvp: np.ndarray,
    eda: np.ndarray,
    temp: np.ndarray,
    label_seg: np.ndarray,
) -> WindowFeatures | None:
    """Compute features for one window. Returns None for unlabelled windows."""
    # The window label is the majority condition over the 700 Hz label signal.
    values, counts = np.unique(label_seg, return_counts=True)
    majority_idx = int(np.argmax(counts))
    majority = int(values[majority_idx])
    if majority not in LABEL_MAP:
        return None

    majority_fraction = float(counts[majority_idx] / len(label_seg))
    # HR/HRV need at least two inter-beat intervals.
    ibi = compute_ibi(bvp)
    if len(ibi) >= 2:
        hr_mean = 60.0 / np.mean(ibi)
        hrv_rmssd = np.sqrt(np.mean(np.diff(ibi) ** 2)) * 1000
        hrv_sdnn = np.std(ibi, ddof=1) * 1000
    else:
        hr_mean = hrv_rmssd = hrv_sdnn = np.nan

    eda = eda.flatten()
    temp = temp.flatten()
    time_axis = np.arange(len(temp)) / FS_TEMP
    slope = linregress(time_axis, temp).slope

    return WindowFeatures(
        hr_mean=round(float(hr_mean), 2) if not np.isnan(hr_mean) else np.nan,
        hrv_rmssd=round(float(hrv_rmssd), 3) if not np.isnan(hrv_rmssd) else np.nan,
        hrv_sdnn=round(float(hrv_sdnn), 3) if not np.isnan(hrv_sdnn) else np.nan,
        eda_mean=round(float(np.mean(eda)), 4),
        eda_std=round(float(np.std(eda)), 4),
        eda_scr_count=int(count_scr_peaks(eda)),
        temp_mean=round(float(np.mean(temp)), 3),
        temp_slope=round(float(slope), 6),
        label=majority,
        label_name=LABEL_MAP[majority],
        majority_label_fraction=round(majority_fraction, 6),
    )


def process_subject(pkl_path: Path, subject_id: int) -> tuple[list[dict[str, object]], SubjectSignalMetadata]:
    """Extract all valid windows from one subject and return subject metadata."""
    with open(pkl_path, "rb") as file:
        raw = pickle.load(file, encoding="latin1")

    labels = raw["label"].flatten()
    wrist = raw["signal"]["wrist"]
    bvp = wrist["BVP"].flatten()
    eda = wrist["EDA"].flatten()
    temp = wrist["TEMP"].flatten()

    win_label = WIN_SEC * FS_LABEL
    step_label = STEP_SEC * FS_LABEL
    records: list[dict[str, object]] = []
    skipped_unlabelled = 0
    window_id = 0
    start = 0

    while start + win_label <= len(labels):
        start_sec = start / FS_LABEL
        # Convert label-signal time to each wrist signal's sampling rate.
        bvp_start = int(start_sec * FS_BVP)
        eda_start = int(start_sec * FS_EDA)
        temp_start = int(start_sec * FS_TEMP)

        if (
            bvp_start + WIN_SEC * FS_BVP > len(bvp)
            or eda_start + WIN_SEC * FS_EDA > len(eda)
            or temp_start + WIN_SEC * FS_TEMP > len(temp)
        ):
            break

        features = extract_features(
            bvp[bvp_start : bvp_start + WIN_SEC * FS_BVP],
            eda[eda_start : eda_start + WIN_SEC * FS_EDA],
            temp[temp_start : temp_start + WIN_SEC * FS_TEMP],
            labels[start : start + win_label],
        )
        if features is None:
            skipped_unlabelled += 1
        else:
            record = features.to_record()
            record.update({
                "subject_id": subject_id,
                "window_id": window_id,
                "start_sec": round(float(start_sec), 3),
                "end_sec": round(float(start_sec + WIN_SEC), 3),
            })
            records.append(record)

        window_id += 1
        start += step_label

    signal_meta = SubjectSignalMetadata(
        subject_id=subject_id,
        source_file=pkl_path.name,
        label_samples=int(len(labels)),
        bvp_samples=int(len(bvp)),
        eda_samples=int(len(eda)),
        temp_samples=int(len(temp)),
        label_duration_s=round(len(labels) / FS_LABEL, 3),
        bvp_duration_s=round(len(bvp) / FS_BVP, 3),
        eda_duration_s=round(len(eda) / FS_EDA, 3),
        temp_duration_s=round(len(temp) / FS_TEMP, 3),
        valid_windows=int(len(records)),
        skipped_unlabelled_windows=int(skipped_unlabelled),
    )
    return records, signal_meta


def apply_zscore(df: pd.DataFrame) -> pd.DataFrame:
    """Apply per-subject z-score normalization to every model feature column."""
    normalized = df.copy()
    normalized[MODEL_FEATURES] = normalized[MODEL_FEATURES].astype(float)
    for _, idx in normalized.groupby("subject_id").groups.items():
        # Normalize each subject against their own physiological baseline.
        subject_features = normalized.loc[idx, MODEL_FEATURES]
        std = subject_features.std(ddof=1).replace(0.0, np.nan)
        normalized.loc[idx, MODEL_FEATURES] = (subject_features - subject_features.mean()) / std
    return normalized


def build_zscore_stats(raw_df: pd.DataFrame, normalized_df: pd.DataFrame) -> pd.DataFrame:
    """Compare raw and normalized feature statistics per subject."""
    rows: list[dict[str, object]] = []
    for subject_id, raw_subject in raw_df.groupby("subject_id", sort=True):
        norm_subject = normalized_df[normalized_df["subject_id"] == subject_id]
        for feature in MODEL_FEATURES:
            rows.append({
                "subject_id": int(subject_id),
                "feature": feature,
                "raw_mean": float(raw_subject[feature].mean()),
                "raw_std": float(raw_subject[feature].std(ddof=1)),
                "normalized_mean": float(norm_subject[feature].mean()),
                "normalized_std": float(norm_subject[feature].std(ddof=1)),
                "n_non_null": int(raw_subject[feature].notna().sum()),
            })
    return pd.DataFrame(rows)


def build_feature_quality(raw_df: pd.DataFrame, subject_meta: list[SubjectSignalMetadata]) -> pd.DataFrame:
    """Summarize label balance, missing features, and signal metadata per subject."""
    meta_by_subject = {row.subject_id: row.to_record() for row in subject_meta}
    rows: list[dict[str, object]] = []
    for subject_id, subject_df in raw_df.groupby("subject_id", sort=True):
        row = dict(meta_by_subject.get(int(subject_id), {}))
        row.update({
            "subject_id": int(subject_id),
            "n_windows": int(len(subject_df)),
            "mean_majority_label_fraction": round(float(subject_df["majority_label_fraction"].mean()), 6),
        })
        for label_name, count in subject_df["label_name"].value_counts().items():
            row[f"n_{label_name}"] = int(count)
        for feature in MODEL_FEATURES:
            row[f"nan_{feature}"] = int(subject_df[feature].isna().sum())
            row[f"pct_nan_{feature}"] = round(float(subject_df[feature].isna().mean()), 6)
        rows.append(row)
    return pd.DataFrame(rows)


def write_metadata(df: pd.DataFrame, subject_meta: list[SubjectSignalMetadata]) -> None:
    """Write extraction settings and dataset-level counts to JSON."""
    metadata = {
        "extraction_date": datetime.now(UTC).isoformat(),
        "window_config": {"window_sec": WIN_SEC, "step_sec": STEP_SEC},
        "sampling_rates_hz": {"bvp": FS_BVP, "eda": FS_EDA, "temp": FS_TEMP, "label": FS_LABEL},
        "label_map": {str(key): value for key, value in LABEL_MAP.items()},
        "normalization": "per_subject_zscore_on_model_features",
        "feature_columns": MODEL_FEATURES,
        "n_subjects": int(df["subject_id"].nunique()),
        "n_windows": int(len(df)),
        "class_counts": {str(label): int(count) for label, count in df["label_name"].value_counts().items()},
        "subject_signal_metadata": [row.to_record() for row in subject_meta],
    }
    with open(FEATURE_METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)


def main() -> None:
    """Run extraction for every raw WESAD subject file."""
    pkl_files = sorted(DATA_DIR.glob("S*.pkl"))
    if not pkl_files:
        raise FileNotFoundError(f"No S*.pkl files found in '{DATA_DIR}'")

    all_records: list[dict[str, object]] = []
    subject_meta: list[SubjectSignalMetadata] = []
    for pkl_path in pkl_files:
        subject_id = int(pkl_path.stem[1:])
        print(f"  Processing {pkl_path.name} ...", end="  ", flush=True)
        records, meta = process_subject(pkl_path, subject_id)
        print(f"{len(records)} windows")
        all_records.extend(records)
        subject_meta.append(meta)

    if not all_records:
        raise RuntimeError("No valid labelled windows were extracted.")

    column_order = [
        "subject_id",
        "window_id",
        "start_sec",
        "end_sec",
        *MODEL_FEATURES,
        "label",
        "label_name",
        "majority_label_fraction",
    ]
    raw_df = pd.DataFrame(all_records)[column_order]
    normalized_df = apply_zscore(raw_df)

    ensure_result_dirs()
    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    normalized_df.to_csv(FEATURES_PATH, index=False)
    build_feature_quality(raw_df, subject_meta).to_csv(FEATURE_QUALITY_PATH, index=False)
    build_zscore_stats(raw_df, normalized_df).to_csv(ZSCORE_STATS_PATH, index=False)
    write_metadata(normalized_df, subject_meta)

    print(f"\nSaved features -> {FEATURES_PATH} ({len(normalized_df)} rows)")
    print(f"Saved feature reports -> {FEATURE_QUALITY_PATH.parent}")
    print(normalized_df["label_name"].value_counts().to_string())


if __name__ == "__main__":
    main()
