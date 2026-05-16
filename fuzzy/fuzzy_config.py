"""Fuzzy experiment settings, linguistic levels, and rule templates."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from shared_config import Feature, Mood


class Level(StrEnum):
    """Linguistic feature levels used in expert rules."""

    VERY_LOW = "very_low"
    LOW = "low"
    MEDIUM_LOW = "medium_low"
    MEDIUM = "medium"
    MEDIUM_HIGH = "medium_high"
    HIGH = "high"
    VERY_HIGH = "very_high"


class MFType(StrEnum):
    """Supported membership-function shapes."""

    TRIMF = "trimf"
    TRAPMF = "trapmf"
    GAUSSMF = "gaussmf"


@dataclass(frozen=True)
class RuleTemplate:
    """Human-readable fuzzy rule before it is compiled to MF indices."""

    conditions: Mapping[Feature, Level]
    consequent: Mood
    weight: float


# Grid axes for the full fuzzy experiment runner.
MF_COUNTS = [3, 5, 7]
MF_TYPES = [MFType.TRIMF, MFType.TRAPMF, MFType.GAUSSMF]

# Main fuzzy switches used by every LOSO fold.
# Data-driven MF centers are estimated from the training fold only.
USE_DATA_DRIVEN_MF = True
# Fallback is used only when no rule fires; fallback_rate reports its impact.
USE_CENTROID_FALLBACK = True
# GA tunes rule weights on training folds while preserving expert weights as the seed solution.
USE_GA_WEIGHTS = True

# Stable class order for activations and exports.
CLASSES = [Mood.BASELINE, Mood.STRESS, Mood.AMUSEMENT]

# Human-readable labels for MF center exports.
MF_LABELS = {
    3: [Level.LOW, Level.MEDIUM, Level.HIGH],
    5: [Level.VERY_LOW, Level.LOW, Level.MEDIUM, Level.HIGH, Level.VERY_HIGH],
    7: [Level.VERY_LOW, Level.LOW, Level.MEDIUM_LOW, Level.MEDIUM,
        Level.MEDIUM_HIGH, Level.HIGH, Level.VERY_HIGH],
}

# Global universe used only when data-driven MF centres are disabled.
UNIVERSE = {
    3: (-1.5, 1.5),
    5: (-2.0, 2.0),
    7: (-2.0, 2.0),
}

# Rule levels are mapped to actual MF indexes for each MF count.
LEVEL_IDX = {
    3: {Level.LOW: 0, Level.MEDIUM: 1, Level.HIGH: 2},
    5: {Level.LOW: 1, Level.MEDIUM: 2, Level.HIGH: 3},
    7: {Level.LOW: 1, Level.MEDIUM: 3, Level.HIGH: 5},
}


# Genetic algorithm defaults for rule-weight tuning.
# GA_TRAIN_SUBSAMPLE keeps optimization practical by scoring a balanced subset.
GA_POP_SIZE = 40
GA_GENERATIONS = 30
GA_MUTATION = 0.15
GA_ELITE = 4
GA_SEED = 42
GA_TRAIN_SUBSAMPLE = 0.4

# Expert rule templates grouped by their target class.
RULE_TEMPLATES = [
    # Stress: higher arousal, lower HRV, and colder/falling skin temperature.
    RuleTemplate(
        conditions={Feature.HR_MEAN: Level.HIGH, Feature.HRV_RMSSD: Level.LOW},
        consequent=Mood.STRESS,
        weight=1.0,
    ),
    RuleTemplate(
        conditions={Feature.EDA_MEAN: Level.HIGH, Feature.HRV_RMSSD: Level.LOW},
        consequent=Mood.STRESS,
        weight=1.0,
    ),
    RuleTemplate(
        conditions={Feature.EDA_SCR_COUNT: Level.HIGH, Feature.HR_MEAN: Level.HIGH},
        consequent=Mood.STRESS,
        weight=1.0,
    ),
    RuleTemplate(
        conditions={Feature.EDA_MEAN: Level.HIGH, Feature.TEMP_MEAN: Level.LOW},
        consequent=Mood.STRESS,
        weight=1.0,
    ),
    RuleTemplate(
        conditions={Feature.HRV_SDNN: Level.LOW, Feature.EDA_MEAN: Level.HIGH},
        consequent=Mood.STRESS,
        weight=1.0,
    ),
    RuleTemplate(
        conditions={Feature.EDA_STD: Level.HIGH, Feature.HR_MEAN: Level.HIGH},
        consequent=Mood.STRESS,
        weight=1.0,
    ),
    RuleTemplate(
        conditions={Feature.HRV_RMSSD: Level.LOW, Feature.TEMP_MEAN: Level.LOW},
        consequent=Mood.STRESS,
        weight=1.0,
    ),
    RuleTemplate(
        conditions={Feature.HR_MEAN: Level.HIGH, Feature.TEMP_MEAN: Level.LOW},
        consequent=Mood.STRESS,
        weight=1.0,
    ),
    RuleTemplate(
        conditions={Feature.TEMP_SLOPE: Level.LOW, Feature.EDA_MEAN: Level.HIGH},
        consequent=Mood.STRESS,
        weight=0.9,
    ),
    RuleTemplate(
        conditions={Feature.TEMP_SLOPE: Level.LOW, Feature.HR_MEAN: Level.HIGH},
        consequent=Mood.STRESS,
        weight=0.9,
    ),
    # Baseline: lower arousal and higher HRV.
    RuleTemplate(
        conditions={Feature.HR_MEAN: Level.LOW, Feature.HRV_RMSSD: Level.HIGH},
        consequent=Mood.BASELINE,
        weight=1.0,
    ),
    RuleTemplate(
        conditions={Feature.EDA_MEAN: Level.LOW, Feature.HR_MEAN: Level.LOW},
        consequent=Mood.BASELINE,
        weight=1.0,
    ),
    RuleTemplate(
        conditions={Feature.HRV_RMSSD: Level.HIGH, Feature.EDA_SCR_COUNT: Level.LOW},
        consequent=Mood.BASELINE,
        weight=1.0,
    ),
    RuleTemplate(
        conditions={Feature.EDA_MEAN: Level.LOW, Feature.TEMP_MEAN: Level.HIGH},
        consequent=Mood.BASELINE,
        weight=1.0,
    ),
    RuleTemplate(
        conditions={Feature.HRV_SDNN: Level.HIGH, Feature.EDA_STD: Level.LOW},
        consequent=Mood.BASELINE,
        weight=1.0,
    ),
    RuleTemplate(
        conditions={Feature.HR_MEAN: Level.LOW, Feature.EDA_SCR_COUNT: Level.LOW},
        consequent=Mood.BASELINE,
        weight=1.0,
    ),
    RuleTemplate(
        conditions={Feature.EDA_MEAN: Level.LOW, Feature.EDA_SCR_COUNT: Level.LOW},
        consequent=Mood.BASELINE,
        weight=1.0,
    ),
    # Amusement: phasic EDA activity with less stress-like HRV/TEMP patterns.
    RuleTemplate(
        conditions={Feature.EDA_SCR_COUNT: Level.HIGH, Feature.HRV_RMSSD: Level.MEDIUM},
        consequent=Mood.AMUSEMENT,
        weight=1.0,
    ),
    RuleTemplate(
        conditions={Feature.HR_MEAN: Level.MEDIUM, Feature.EDA_SCR_COUNT: Level.HIGH},
        consequent=Mood.AMUSEMENT,
        weight=0.9,
    ),
    RuleTemplate(
        conditions={Feature.EDA_SCR_COUNT: Level.HIGH, Feature.TEMP_MEAN: Level.MEDIUM},
        consequent=Mood.AMUSEMENT,
        weight=0.9,
    ),
    RuleTemplate(
        conditions={Feature.TEMP_MEAN: Level.HIGH, Feature.HRV_RMSSD: Level.MEDIUM},
        consequent=Mood.AMUSEMENT,
        weight=0.8,
    ),
    RuleTemplate(
        conditions={Feature.TEMP_MEAN: Level.HIGH, Feature.EDA_SCR_COUNT: Level.MEDIUM},
        consequent=Mood.AMUSEMENT,
        weight=0.8,
    ),
]