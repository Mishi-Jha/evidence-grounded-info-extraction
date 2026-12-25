import math

import pytest

from crf_extraction.schema import ItemPrediction
from crf_extraction.uncertainty import (
    abstain, cross_fitted_thresholds, expected_calibration_error, tune_threshold,
)


def pred(value, **p):
    return ItemPrediction(item="x", value=value, probabilities=p, confidence=p[value])


def test_abstain_rejects_and_recovers():
    p = pred("y", y=0.6, n=0.1, unknown=0.3)
    assert abstain(p, 0.5).value == "y"
    rejected = abstain(p, 0.7)
    assert rejected.value == "unknown" and rejected.flags == ["low_confidence"]
    q = pred("unknown", y=0.4, n=0.0, unknown=0.6)
    assert abstain(q, 0.5) == q
    assert (abstain(q, 0.3).value, abstain(q, 0.3).confidence) == ("y", 0.4)


def test_abstain_ignores_predictions_without_probabilities():
    p = ItemPrediction(item="x", value="y")
    assert abstain(p, 0.99) == p


def test_tune_threshold_prefers_strict_on_ties():
    assert tune_threshold(lambda t, ids: -abs(t - 0.4), [0], [0.2, 0.4, 0.6]) == 0.4
    assert tune_threshold(lambda t, ids: 1.0, [0], [0.2, 0.6]) == 0.6


def test_cross_fitting_never_uses_the_held_out_note():
    seen = []

    def score(t, ids):
        seen.append(tuple(ids))
        return t

    th = cross_fitted_thresholds(score, 6, [0.1, 0.9], folds=3)
    assert set(th) == {0.9}
    folds = set(seen)
    assert len(folds) == 3 and all(len(f) == 4 for f in folds)
    assert all(any(n not in f for f in folds) for n in range(6))


def test_ece():
    assert expected_calibration_error([1.0, 1.0], [True, True]) == 0
    assert expected_calibration_error([0.9] * 2, [True, False]) == pytest.approx(0.4)
    assert math.isnan(expected_calibration_error([], []))
