"""Scikit-learn model registry for WESAD mood classification."""

from __future__ import annotations

from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

# Linear Regression is excluded because WESAD labels are discrete classes.
MODEL_REGISTRY: dict[str, BaseEstimator] = {
    "logistic_regression": LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        C=1,
        class_weight="balanced",
        random_state=42,
    ),
    "decision_tree": DecisionTreeClassifier(
        max_depth=6,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ),
}