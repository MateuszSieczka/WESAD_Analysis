"""Genetic algorithm for optimizing fuzzy rule weights."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from fuzzy.fuzzy_config import (
    GA_ELITE,
    GA_GENERATIONS,
    GA_MUTATION,
    GA_POP_SIZE,
    GA_SEED,
    GA_TRAIN_SUBSAMPLE,
    MFType,
)
from shared_config import Feature, MetaCol, Mood


@dataclass(frozen=True)
class GAResult:
    """Best rule weights and metadata from one GA optimization run."""

    weights: np.ndarray
    best_score: float
    eval_size: int
    pop_size: int
    generations: int
    mutation: float
    elite: int
    seed: int
    subsample: float
    elapsed_s: float


def optimize_rule_weights(
    train_df: pd.DataFrame,
    features: list[Feature],
    n_mf: int,
    mf_type: MFType,
    n_rules: int,
    *,
    data_driven_centers: dict[Feature, np.ndarray] | None = None,
    class_centroids: dict[Mood, dict[Feature, float]] | None = None,
    pop_size: int = GA_POP_SIZE,
    n_gen: int = GA_GENERATIONS,
    mutation: float = GA_MUTATION,
    elite: int = GA_ELITE,
    seed: int = GA_SEED,
    subsample: float = GA_TRAIN_SUBSAMPLE,
) -> GAResult:
    """Run a genetic algorithm to optimize n_rules rule weights on train_df."""
    from fuzzy.fuzzy_engine import FuzzyClassifier

    start = time.perf_counter()
    rng = np.random.default_rng(seed)

    if n_rules == 0:
        return GAResult(
            weights=np.array([], dtype=float),
            best_score=0.0,
            eval_size=0,
            pop_size=pop_size,
            generations=n_gen,
            mutation=mutation,
            elite=elite,
            seed=seed,
            subsample=subsample,
            elapsed_s=0.0,
        )

    if 0.0 < subsample < 1.0:
        eval_df = _balanced_subsample(train_df, subsample, seed)
    else:
        eval_df = train_df

    # The GA optimizes macro F1 on training data only.
    eval_labels = [Mood(value) for value in eval_df[MetaCol.LABEL_NAME.value]]

    def _fitness(weights: np.ndarray) -> float:
        clf = FuzzyClassifier(
            features,
            n_mf,
            mf_type,
            data_driven_centers=data_driven_centers,
            rule_weights=weights,
            class_centroids=class_centroids,
        )
        preds = clf.predict(eval_df)
        return float(f1_score(eval_labels, preds, average="macro", zero_division=0))

    template_clf = FuzzyClassifier(features, n_mf, mf_type)
    template_weights = np.array([rule.weight for rule in template_clf.rules], dtype=float)

    # First candidate keeps expert rule weights as the baseline solution.
    population = rng.uniform(0.3, 1.0, (pop_size, n_rules))
    population[0] = np.clip(template_weights, 0.0, 1.0)

    best_weights = population[0].copy()
    best_score = _fitness(best_weights)

    for _ in range(n_gen):
        scores = np.array([_fitness(individual) for individual in population])
        best_idx = int(np.argmax(scores))
        if scores[best_idx] > best_score:
            best_score = float(scores[best_idx])
            best_weights = population[best_idx].copy()

        # Elitism preserves the strongest candidates before crossover/mutation.
        elite_idx = np.argsort(scores)[-elite:]
        new_population = [population[idx].copy() for idx in elite_idx]

        while len(new_population) < pop_size:
            parent_1 = _tournament(population, scores, rng)
            parent_2 = _tournament(population, scores, rng)
            child = _crossover(parent_1, parent_2, rng)
            child = _mutate(child, mutation, rng)
            new_population.append(child)

        population = np.array(new_population)

    return GAResult(
        weights=best_weights,
        best_score=round(best_score, 6),
        eval_size=int(len(eval_df)),
        pop_size=pop_size,
        generations=n_gen,
        mutation=mutation,
        elite=elite,
        seed=seed,
        subsample=subsample,
        elapsed_s=round(time.perf_counter() - start, 6),
    )


def _tournament(
    population: np.ndarray,
    scores: np.ndarray,
    rng: np.random.Generator,
    k: int = 2,
) -> np.ndarray:
    """Pick the better candidate from a small random group."""
    idx = rng.integers(0, len(population), size=k)
    winner = idx[int(np.argmax(scores[idx]))]
    return population[winner].copy()


def _crossover(parent_1: np.ndarray, parent_2: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mix two parent weight vectors into one child vector."""
    mask = rng.random(len(parent_1)) < 0.5
    return np.where(mask, parent_1, parent_2)


def _mutate(individual: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Randomly replace some weights while keeping them in [0, 1]."""
    mask = rng.random(len(individual)) < rate
    mutated = individual.copy()
    mutated[mask] = rng.uniform(0.0, 1.0, int(mask.sum()))
    return np.clip(mutated, 0.0, 1.0)


def _balanced_subsample(train_df: pd.DataFrame, subsample: float, seed: int) -> pd.DataFrame:
    """Sample the same fraction from each class for faster GA scoring."""
    return train_df.groupby(MetaCol.LABEL_NAME.value, group_keys=False).sample(
        frac=subsample,
        random_state=seed,
    )