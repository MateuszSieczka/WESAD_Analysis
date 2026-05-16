"""Fuzzy logic engine for WESAD mood recognition."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Union

import numpy as np
import pandas as pd

from evaluation_data import clean_for_features
from evaluation_metrics import (
    EvaluationArtifacts,
    EvaluationDiagnostics,
    PredictionRecord,
    TestSubjectRecord,
    confusion_rows,
    merge_records,
    metrics_for_predictions,
    safe_mean,
    with_scope,
)
from fuzzy.fuzzy_config import (
    CLASSES,
    LEVEL_IDX,
    Level,
    RULE_TEMPLATES,
    UNIVERSE,
    USE_DATA_DRIVEN_MF,
    USE_CENTROID_FALLBACK,
    USE_GA_WEIGHTS,
    MFType,
)
from shared_config import ArtifactScope, EvaluationConfig, Feature, MetaCol, Method, Mood

if TYPE_CHECKING:
    from fuzzy.fuzzy_weights_ga import GAResult


@dataclass(frozen=True)
class TriMF:
    """Triangular membership function with points a <= b <= c."""

    a: float
    b: float
    c: float

    def evaluate(self, value: float) -> float:
        """Return membership degree in [0, 1] for one value."""
        if np.isnan(value):
            return 0.0
        if self.a == self.b:
            return 1.0 if value <= self.b else max(0.0, (self.c - value) / (self.c - self.b))
        if self.b == self.c:
            return 1.0 if value >= self.b else max(0.0, (value - self.a) / (self.b - self.a))
        if value <= self.a or value >= self.c:
            return 0.0
        if value <= self.b:
            return (value - self.a) / (self.b - self.a)
        return (self.c - value) / (self.c - self.b)


@dataclass(frozen=True)
class TrapMF:
    """Trapezoidal membership function with points a <= b <= c <= d."""

    a: float
    b: float
    c: float
    d: float

    def evaluate(self, value: float) -> float:
        """Return membership degree in [0, 1] for one value."""
        if np.isnan(value):
            return 0.0
        if self.a == self.b:
            if value <= self.c:
                return 1.0
            return max(0.0, (self.d - value) / (self.d - self.c)) if self.d > self.c else 1.0
        if self.c == self.d:
            if value >= self.b:
                return 1.0
            return max(0.0, (value - self.a) / (self.b - self.a)) if self.b > self.a else 1.0
        if value <= self.a or value >= self.d:
            return 0.0
        if value < self.b:
            return (value - self.a) / (self.b - self.a)
        if value <= self.c:
            return 1.0
        return (self.d - value) / (self.d - self.c)


@dataclass(frozen=True)
class GaussMF:
    """Gaussian membership function defined by mean and sigma."""

    mean: float
    sigma: float

    def evaluate(self, value: float) -> float:
        """Return membership degree in [0, 1] for one value."""
        if np.isnan(value):
            return 0.0
        return float(np.exp(-0.5 * ((value - self.mean) / self.sigma) ** 2))


# Short aliases make fuzzy method signatures easier to read.
MembershipFunction = Union[TriMF, TrapMF, GaussMF]
MembershipDegrees = dict[Feature, list[float]]
ClassActivations = dict[Mood, float]
ClassCentroids = dict[Mood, dict[Feature, float]]


@dataclass(frozen=True)
class CompiledRule:
    """Rule template converted to MF indices for the current feature set."""

    rule_id: int
    conditions: dict[Feature, int]
    consequent: Mood
    weight: float
    conditions_json: str
    conditions_label: str


@dataclass(frozen=True)
class FuzzyPrediction:
    """Prediction plus diagnostics used in exported fuzzy tables."""

    predicted: Mood
    activations: ClassActivations
    fallback_used: bool
    fallback_strategy: str
    active_rule_count: int


@dataclass(frozen=True)
class FuzzyFoldMetadata:
    """LOSO fold metadata for one fuzzy configuration."""

    test_subject_id: int
    n_rules: int
    active_rules: int
    effective_rules: int
    n_train: int
    n_test: int
    fallback_rate: float
    avg_active_rules: float
    ga_best_train_f1: float | None
    ga_elapsed_s: float
    time_ms: float

    def to_record(self, base_metadata: Mapping[str, object]) -> dict[str, object]:
        """Merge fold diagnostics with experiment metadata for export."""
        record = dict(base_metadata)
        record.update({
            "test_subject_id": self.test_subject_id,
            "n_rules": self.n_rules,
            "active_rules": self.active_rules,
            "effective_rules": self.effective_rules,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "fallback_rate": round(self.fallback_rate, 6),
            "avg_active_rules": round(self.avg_active_rules, 6),
            "ga_best_train_f1": self.ga_best_train_f1,
            "ga_elapsed_s": self.ga_elapsed_s,
            "time_ms": round(self.time_ms, 6),
        })
        return record


def build_mf_params(n_mf: int, mf_type: MFType) -> list[MembershipFunction]:
    """Build evenly spaced membership functions for a normalized feature."""
    u_min, u_max = UNIVERSE[n_mf]
    centers = np.linspace(u_min, u_max, n_mf)
    step = float(centers[1] - centers[0]) if n_mf > 1 else float(u_max - u_min)
    params: list[MembershipFunction] = []

    for idx, center in enumerate(centers):
        center = float(center)
        left = float(centers[idx - 1]) if idx > 0 else u_min
        right = float(centers[idx + 1]) if idx < n_mf - 1 else u_max

        if mf_type == MFType.TRIMF:
            params.append(TriMF(left, center, right))
        elif mf_type == MFType.TRAPMF:
            plateau = step * 0.25
            params.append(TrapMF(left, max(left, center - plateau), min(right, center + plateau), right))
        elif mf_type == MFType.GAUSSMF:
            params.append(GaussMF(center, max(step / 2.0, 1e-9)))

    return params


def build_mf_params_from_centers(centers: np.ndarray, mf_type: MFType) -> list[MembershipFunction]:
    """Build membership functions around data-driven center points."""
    n_mf = len(centers)
    params: list[MembershipFunction] = []

    for idx in range(n_mf):
        center = float(centers[idx])
        is_left = idx == 0
        is_right = idx == n_mf - 1
        left = float(centers[idx - 1]) if not is_left else center
        right = float(centers[idx + 1]) if not is_right else center

        if mf_type == MFType.TRIMF:
            params.append(TriMF(left, center, right))
        elif mf_type == MFType.TRAPMF:
            if is_left:
                next_center = float(centers[1]) if n_mf > 1 else center + 1.0
                step = next_center - center
                params.append(TrapMF(center, center, center + step * 0.25, next_center))
            elif is_right:
                prev_center = float(centers[-2]) if n_mf > 1 else center - 1.0
                step = center - prev_center
                params.append(TrapMF(prev_center, center - step * 0.25, center, center))
            else:
                step_left = center - float(centers[idx - 1])
                step_right = float(centers[idx + 1]) - center
                params.append(
                    TrapMF(float(centers[idx - 1]), center - step_left * 0.25, center + step_right * 0.25, float(centers[idx + 1]))
                )
        elif mf_type == MFType.GAUSSMF:
            if n_mf == 1:
                sigma = 1.0
            elif is_left:
                sigma = (float(centers[1]) - center) / 2.0
            elif is_right:
                sigma = (center - float(centers[-2])) / 2.0
            else:
                sigma = (float(centers[idx + 1]) - float(centers[idx - 1])) / 4.0
            params.append(GaussMF(center, max(sigma, 1e-9)))

    return params


class FuzzyClassifier:
    """Small fuzzy classifier using max-min inference and singleton outputs."""

    def __init__(
        self,
        features: list[Feature],
        n_mf: int,
        mf_type: MFType,
        *,
        data_driven_centers: dict[Feature, np.ndarray] | None = None,
        rule_weights: np.ndarray | None = None,
        class_centroids: ClassCentroids | None = None,
    ):
        """Prepare MFs, compile rules, and attach optional GA/fallback data."""
        self.features = features
        self.n_mf = n_mf
        self.mf_type = mf_type
        self.class_centroids = class_centroids

        if data_driven_centers is not None:
            self.mf_params_per_feature: dict[Feature, list[MembershipFunction]] = {}
            for feature in features:
                self.mf_params_per_feature[feature] = build_mf_params_from_centers(
                    data_driven_centers[feature],
                    self.mf_type,
                )
        else:
            global_params = build_mf_params(n_mf, self.mf_type)
            self.mf_params_per_feature = {feature: global_params for feature in features}

        self.rules = self._compile_rules()
        # GA returns one optimized weight per compiled rule.
        if rule_weights is not None and len(rule_weights) == len(self.rules):
            self.rules = [
                CompiledRule(
                    rule.rule_id,
                    rule.conditions,
                    rule.consequent,
                    float(weight),
                    rule.conditions_json,
                    rule.conditions_label,
                )
                for rule, weight in zip(self.rules, rule_weights)
            ]

    def _compile_rules(self) -> list[CompiledRule]:
        """Keep only rules whose features exist in the active feature set."""
        feature_set = set(self.features)
        level_map = LEVEL_IDX[self.n_mf]
        compiled: list[CompiledRule] = []

        for rule_id, template in enumerate(RULE_TEMPLATES):
            conditions = template.conditions
            if all(feature in feature_set for feature in conditions):
                indexed: dict[Feature, int] = {}
                for feature, level in conditions.items():
                    indexed[feature] = level_map[level]
                compiled.append(
                    CompiledRule(
                        rule_id=rule_id,
                        conditions=indexed,
                        consequent=template.consequent,
                        weight=template.weight,
                        conditions_json=_conditions_json(conditions),
                        conditions_label=_conditions_label(conditions),
                    )
                )

        return compiled

    def _fuzzify(self, row: pd.Series) -> MembershipDegrees:
        """Convert one numeric row into membership degrees per feature."""
        degrees: MembershipDegrees = {}
        for feature in self.features:
            value = float(row[feature.value])
            degrees[feature] = []
            for membership_function in self.mf_params_per_feature[feature]:
                degrees[feature].append(membership_function.evaluate(value))
        return degrees

    def _infer(self, degrees: MembershipDegrees) -> tuple[ClassActivations, int]:
        """Apply all compiled rules and return class activations."""
        activations = {cls: 0.0 for cls in CLASSES}
        active_rule_count = 0
        for rule in self.rules:
            condition_degrees: list[float] = []
            for feature, mf_index in rule.conditions.items():
                condition_degrees.append(degrees[feature][mf_index])

            strength = min(condition_degrees) * rule.weight if condition_degrees else 0.0
            if strength > 1e-12:
                active_rule_count += 1
            if strength > activations[rule.consequent]:
                activations[rule.consequent] = strength
        return activations, active_rule_count

    def _defuzz(self, activations: ClassActivations) -> Mood | None:
        """Select the strongest class, or None when no rule fired."""
        best = max(activations, key=lambda mood: activations[mood])
        return best if activations[best] > 0.0 else None

    def _centroid_fallback(self, row: pd.Series) -> Mood:
        """Choose the nearest class centroid when no fuzzy rule fires."""
        if self.class_centroids is None:
            return Mood.BASELINE

        best_cls = Mood.BASELINE
        best_dist = float("inf")
        for cls, centroid in self.class_centroids.items():
            squared_distance = 0.0
            for feature in self.features:
                feature_delta = float(row[feature.value]) - centroid[feature]
                squared_distance += feature_delta * feature_delta
            if squared_distance < best_dist:
                best_dist = squared_distance
                best_cls = cls
        return best_cls

    def predict_one_debug(self, row: pd.Series) -> FuzzyPrediction:
        """Predict one row and include activation diagnostics."""
        activations, active_rule_count = self._infer(self._fuzzify(row))
        result = self._defuzz(activations)
        fallback_used = False

        if result is None:
            fallback_used = True
            if self.class_centroids is not None:
                fallback_strategy = "nearest_centroid"
                result = self._centroid_fallback(row)
            else:
                fallback_strategy = "default_baseline"
                result = Mood.BASELINE
        else:
            fallback_strategy = "none"

        return FuzzyPrediction(
            predicted=result,
            activations=activations,
            fallback_used=fallback_used,
            fallback_strategy=fallback_strategy,
            active_rule_count=active_rule_count,
        )

    def predict_one(self, row: pd.Series) -> Mood:
        """Predict only the class label for one row."""
        return self.predict_one_debug(row).predicted

    def predict(self, df: pd.DataFrame) -> list[Mood]:
        """Predict class labels for all rows in a DataFrame."""
        return [self.predict_one(row) for _, row in df.iterrows()]

    def predict_debug(self, df: pd.DataFrame) -> list[FuzzyPrediction]:
        """Predict all rows and keep diagnostics for export."""
        return [self.predict_one_debug(row) for _, row in df.iterrows()]


def evaluate_loso(
    df: pd.DataFrame,
    features: list[Feature],
    n_mf: int,
    mf_type: MFType,
    *,
    run_id: str,
    config_id: str,
    n_attrs: int,
    feature_set_name: str,
) -> EvaluationArtifacts:
    """Run LOSO evaluation for one fuzzy configuration."""
    # Local imports avoid a circular import with the GA module.
    from fuzzy.fuzzy_mf_tuning import compute_class_centroids, compute_mf_centers, mf_center_rows
    from fuzzy.fuzzy_weights_ga import GAResult, optimize_rule_weights

    label_col = MetaCol.LABEL_NAME.value
    subject_col = MetaCol.SUBJECT_ID.value
    window_col = MetaCol.WINDOW_ID.value
    base_meta = EvaluationConfig(
        run_id=run_id,
        method=Method.FUZZY,
        config_id=config_id,
        n_attrs=n_attrs,
        feature_set_name=feature_set_name,
        features=features,
        extras={
            "n_mf": n_mf,
            "mf_type": mf_type.value,
            "data_driven_mf": USE_DATA_DRIVEN_MF,
            "centroid_fallback": USE_CENTROID_FALLBACK,
            "ga_weights": USE_GA_WEIGHTS,
        },
    ).to_record()

    cleaning = clean_for_features(df, features, metadata=base_meta)
    clean_df = cleaning.clean_df
    subjects = sorted(clean_df[subject_col].unique())

    reference_clf = FuzzyClassifier(features, n_mf, mf_type)
    reference_rules = reference_clf.rules
    n_rules = len(reference_rules)

    all_y_true: list[str] = []
    all_y_pred: list[str] = []
    per_window_times: list[float] = []
    per_subject_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    confusion: list[dict[str, object]] = []
    ga_weight_rows: list[dict[str, object]] = []
    mf_center_export_rows: list[dict[str, object]] = []
    fallback_rates: list[float] = []
    active_rule_means: list[float] = []
    effective_rule_counts: list[int] = []
    ga_scores: list[float] = []
    ga_times: list[float] = []

    for subject in subjects:
        # One subject is held out; all other subjects define MFs, GA weights, and centroids.
        test_mask = clean_df[subject_col] == subject
        train_df = clean_df[~test_mask]
        test_df = clean_df[test_mask]
        if test_df.empty:
            continue

        fold_identity = TestSubjectRecord(test_subject_id=int(subject)).to_record(base_meta)
        data_driven_centers = compute_mf_centers(train_df, features, n_mf) if USE_DATA_DRIVEN_MF else None
        class_centroids = compute_class_centroids(train_df, features) if USE_CENTROID_FALLBACK else None
        mf_center_export_rows.extend(mf_center_rows(data_driven_centers, n_mf=n_mf, metadata=fold_identity))

        # GA is a training-fold optimization; test rows are not used here.
        ga_result: GAResult | None = None
        rule_weights: np.ndarray | None = None
        if USE_GA_WEIGHTS and n_rules > 0:
            ga_result = optimize_rule_weights(
                train_df,
                features,
                n_mf,
                mf_type,
                n_rules,
                data_driven_centers=data_driven_centers,
                class_centroids=class_centroids,
            )
            rule_weights = ga_result.weights
            ga_scores.append(float(ga_result.best_score))
            ga_times.append(float(ga_result.elapsed_s))

        clf = FuzzyClassifier(
            features,
            n_mf,
            mf_type,
            data_driven_centers=data_driven_centers,
            rule_weights=rule_weights,
            class_centroids=class_centroids,
        )

        predict_start = time.perf_counter()
        debug_predictions = clf.predict_debug(test_df)
        predict_elapsed = time.perf_counter() - predict_start

        y_test = test_df[label_col].astype(str).tolist()
        predictions = [prediction.predicted.value for prediction in debug_predictions]
        n_test = len(test_df)
        per_sample_time = predict_elapsed / n_test if n_test else 0.0

        per_window_times.extend([per_sample_time] * n_test)
        all_y_true.extend(y_test)
        all_y_pred.extend(predictions)

        fallback_rate = float(np.mean([prediction.fallback_used for prediction in debug_predictions])) if debug_predictions else 0.0
        avg_active_rules = float(np.mean([prediction.active_rule_count for prediction in debug_predictions])) if debug_predictions else 0.0
        weights_for_effective = rule_weights if rule_weights is not None else np.array([rule.weight for rule in reference_rules], dtype=float)
        effective_rules = int(np.sum(weights_for_effective > 0.05))
        fallback_rates.append(fallback_rate)
        active_rule_means.append(avg_active_rules)
        effective_rule_counts.append(effective_rules)

        fold_metadata = FuzzyFoldMetadata(
            test_subject_id=int(subject),
            n_rules=n_rules,
            active_rules=n_rules,
            effective_rules=effective_rules,
            n_train=int(len(train_df)),
            n_test=int(n_test),
            fallback_rate=fallback_rate,
            avg_active_rules=avg_active_rules,
            ga_best_train_f1=ga_result.best_score if ga_result else None,
            ga_elapsed_s=ga_result.elapsed_s if ga_result else 0.0,
            time_ms=per_sample_time * 1000,
        ).to_record(base_meta)
        per_subject_rows.append(merge_records(fold_metadata, metrics_for_predictions(y_test, predictions)))
        confusion.extend(confusion_rows(y_test, predictions, metadata=with_scope(fold_metadata, ArtifactScope.SUBJECT.value)))
        ga_weight_rows.extend(_ga_weight_rows(reference_rules, clf.rules, ga_result, fold_metadata))

        for (row_index, row), debug_prediction in zip(test_df.iterrows(), debug_predictions):
            activations = debug_prediction.activations
            sorted_activations = sorted((float(value) for value in activations.values()), reverse=True)
            confidence = sorted_activations[0] if sorted_activations else 0.0
            margin = sorted_activations[0] - sorted_activations[1] if len(sorted_activations) > 1 else confidence
            prediction_record = PredictionRecord(
                test_subject_id=int(row[subject_col]),
                window_id=int(row[window_col]) if window_col in test_df.columns else int(row_index),
                true_label=str(row[label_col]),
                predicted_label=debug_prediction.predicted.value,
                extra_columns={
                "baseline_activation": round(float(activations[Mood.BASELINE]), 6),
                "stress_activation": round(float(activations[Mood.STRESS]), 6),
                "amusement_activation": round(float(activations[Mood.AMUSEMENT]), 6),
                "confidence": round(confidence, 6),
                "activation_margin": round(margin, 6),
                "fallback_used": bool(debug_prediction.fallback_used),
                "fallback_strategy": debug_prediction.fallback_strategy,
                "active_rule_count": int(debug_prediction.active_rule_count),
                },
            )
            prediction_rows.append(prediction_record.to_record(base_meta))

    summary = merge_records(base_meta, metrics_for_predictions(all_y_true, all_y_pred), {
        "n_subjects": int(len(per_subject_rows)),
        "n_windows": int(len(all_y_true)),
        "n_clean_windows": int(len(clean_df)),
        "n_dropped_windows": int(len(df) - len(clean_df)),
        "n_rules": n_rules,
        "active_rules": n_rules,
        "effective_rules": round(safe_mean(effective_rule_counts), 6),
        "fallback_rate": round(safe_mean(fallback_rates), 6),
        "avg_active_rules": round(safe_mean(active_rule_means), 6),
        "ga_best_train_f1": round(safe_mean(ga_scores), 6),
        "ga_elapsed_s": round(float(np.sum(ga_times)), 6),
        "time_ms": round(safe_mean(per_window_times) * 1000, 6),
    })
    confusion.extend(confusion_rows(all_y_true, all_y_pred, metadata=with_scope(base_meta, ArtifactScope.OVERALL.value)))

    return EvaluationArtifacts(
        summary=summary,
        per_subject=per_subject_rows,
        predictions=prediction_rows,
        confusion=confusion,
        cleaning=cleaning.report,
        diagnostics=EvaluationDiagnostics(ga_weights=ga_weight_rows, mf_centers=mf_center_export_rows),
    )


def _conditions_json(conditions: Mapping[Feature, Level]) -> str:
    """Serialize rule conditions for stable CSV grouping."""
    return json.dumps({feature.value: level.value for feature, level in conditions.items()}, sort_keys=True)


def _conditions_label(conditions: Mapping[Feature, Level]) -> str:
    """Create a compact human-readable rule condition label."""
    return ";".join(f"{feature.value}:{level.value}" for feature, level in conditions.items())


def _ga_weight_rows(
    reference_rules: list[CompiledRule],
    optimized_rules: list[CompiledRule],
    ga_result: "GAResult | None",
    metadata: dict[str, object],
) -> list[dict[str, object]]:
    """Export original and optimized weights for every compiled rule."""
    rows: list[dict[str, object]] = []
    ga_best_train_f1 = ga_result.best_score if ga_result else None
    ga_eval_size = ga_result.eval_size if ga_result else None
    ga_pop_size = ga_result.pop_size if ga_result else None
    ga_generations = ga_result.generations if ga_result else None
    ga_mutation = ga_result.mutation if ga_result else None
    ga_elite = ga_result.elite if ga_result else None
    ga_seed = ga_result.seed if ga_result else None
    ga_subsample = ga_result.subsample if ga_result else None
    ga_elapsed_s = ga_result.elapsed_s if ga_result else 0.0

    for template_rule, optimized_rule in zip(reference_rules, optimized_rules):
        row = dict(metadata)
        row.update({
            "rule_id": template_rule.rule_id,
            "rule_conditions": template_rule.conditions_label,
            "rule_conditions_json": template_rule.conditions_json,
            "rule_output": template_rule.consequent.value,
            "template_weight": float(template_rule.weight),
            "optimized_weight": float(optimized_rule.weight),
            "weight_delta": round(float(optimized_rule.weight - template_rule.weight), 6),
            "ga_best_train_f1": ga_best_train_f1,
            "ga_eval_size": ga_eval_size,
            "ga_pop_size": ga_pop_size,
            "ga_generations": ga_generations,
            "ga_mutation": ga_mutation,
            "ga_elite": ga_elite,
            "ga_seed": ga_seed,
            "ga_subsample": ga_subsample,
            "ga_elapsed_s": ga_elapsed_s,
        })
        rows.append(row)
    return rows