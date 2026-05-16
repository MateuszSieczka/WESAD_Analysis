"""Typed names shared by extraction, ML, fuzzy, and reporting code.

Centralizing column and class names as enums removes magic strings from the
rest of the project and gives static type checking on feature, mood, and
method identifiers.
"""

import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Mapping, Sequence


class Feature(StrEnum):
    """Feature columns used by ML and fuzzy experiments."""

    HR_MEAN = "hr_mean"
    HRV_RMSSD = "hrv_rmssd"
    HRV_SDNN = "hrv_sdnn"
    EDA_MEAN = "eda_mean"
    EDA_STD = "eda_std"
    EDA_SCR_COUNT = "eda_scr_count"
    TEMP_MEAN = "temp_mean"
    TEMP_SLOPE = "temp_slope"


# String column list used by pandas exports and metadata files.
MODEL_FEATURES: list[str] = [feature.value for feature in Feature]


class Method(StrEnum):
    """Experiment family names written to result tables."""

    FUZZY = "fuzzy"
    ML = "ml"


class ArtifactScope(StrEnum):
    """Confusion-matrix scope labels."""

    SUBJECT = "subject"
    OVERALL = "overall"


@dataclass(frozen=True)
class EvaluationConfig:
    """Common metadata for one evaluated experiment configuration."""

    run_id: str
    method: Method
    config_id: str
    n_attrs: int
    feature_set_name: str
    features: Sequence[Feature]
    extras: Mapping[str, object] = field(default_factory=dict)

    def to_record(self) -> dict[str, object]:
        """Return flat metadata columns suitable for pandas/CSV exports."""
        record: dict[str, object] = {
            "run_id": self.run_id,
            "method": self.method.value,
            "config_id": self.config_id,
            "n_attrs": self.n_attrs,
            "feature_set_name": self.feature_set_name,
            "features_json": json.dumps([feature.value for feature in self.features]),
        }
        record.update(self.extras)
        return record


# Feature-set axis shared by ML and fuzzy grids.
ATTR_SETS = {
    3: [Feature.HR_MEAN, Feature.HRV_RMSSD, Feature.EDA_SCR_COUNT],
    5: [Feature.HR_MEAN, Feature.HRV_RMSSD, Feature.EDA_MEAN, Feature.EDA_SCR_COUNT, Feature.TEMP_MEAN],
    8: [Feature.HR_MEAN, Feature.HRV_RMSSD, Feature.HRV_SDNN, Feature.EDA_MEAN, Feature.EDA_STD, Feature.EDA_SCR_COUNT,
        Feature.TEMP_MEAN, Feature.TEMP_SLOPE],
}


class Mood(StrEnum):
    """Target classes used by WESAD labels and predictions."""

    BASELINE = "baseline"
    STRESS = "stress"
    AMUSEMENT = "amusement"


# Stable order for per-class metrics and confusion matrices.
CLASS_ORDER = [Mood.BASELINE.value, Mood.STRESS.value, Mood.AMUSEMENT.value]


class MetaCol(StrEnum):
    """Technical columns required by evaluation code."""

    SUBJECT_ID = "subject_id"
    WINDOW_ID = "window_id"
    LABEL = "label"
    LABEL_NAME = "label_name"