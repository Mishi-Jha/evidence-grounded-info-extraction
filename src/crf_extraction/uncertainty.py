"""Uncertainty handling: when to trust a known value, and how good the confidences are."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from sklearn.model_selection import KFold

from crf_extraction.schema import UNKNOWN, ItemPrediction


def abstain(prediction: ItemPrediction, threshold: float) -> ItemPrediction:
    """Keep the most likely *known* value if its probability reaches ``threshold``.

    Unlike plain argmax, a threshold below 0.5 can also recover a known value that lost
    to ``unknown``; one above 0.5 is stricter. Predictions without probabilities (baseline,
    no-evidence items) pass through unchanged.
    """
    known = {v: p for v, p in prediction.probabilities.items() if v != UNKNOWN}
    if not known:
        return prediction
    value = max(known, key=known.__getitem__)
    if known[value] >= threshold:
        return prediction.model_copy(update={"value": value, "confidence": min(1.0, known[value])})
    if prediction.value == UNKNOWN:
        return prediction
    return prediction.rejected("low_confidence")


def tune_threshold(
    score: Callable[[float, Sequence[int]], float],
    note_ids: Sequence[int],
    grid: Sequence[float],
) -> float:
    """Threshold with the best ``score(threshold, note_ids)``; ties go to the strictest."""
    return max(grid, key=lambda t: (round(score(t, note_ids), 12), t))


def cross_fitted_thresholds(
    score: Callable[[float, Sequence[int]], float],
    n_notes: int,
    grid: Sequence[float],
    folds: int = 5,
    seed: int = 0,
) -> np.ndarray:
    """Per-note threshold tuned on the *other* folds, so tuned scores stay unbiased."""
    if n_notes < 2:
        raise ValueError("cross-fitting needs at least two notes")
    thresholds = np.empty(n_notes)
    splitter = KFold(min(folds, n_notes), shuffle=True, random_state=seed)
    for fit, held_out in splitter.split(np.arange(n_notes)):
        thresholds[held_out] = tune_threshold(score, fit.tolist(), grid)
    return thresholds


def expected_calibration_error(
    confidence: Sequence[float], correct: Sequence[bool], bins: int = 10
) -> float:
    """Mean |accuracy - confidence| over equal-width bins, weighted by bin size."""
    conf, ok = np.asarray(confidence, float), np.asarray(correct, float)
    if conf.size == 0:
        return float("nan")
    which = np.minimum((conf * bins).astype(int), bins - 1)
    return float(
        sum(
            (which == b).mean() * abs(ok[which == b].mean() - conf[which == b].mean())
            for b in np.unique(which)
        )
    )
