"""Shared-task metric plus diagnostics.

Official metric (``scoring.py`` in hltfbk/CRF-filling-CL4Health2026): macro-F1 over the
labels occurring in one note's 134 items, averaged over notes. The paper only says
"macro-F1"; the per-note averaging comes from that script.

Label views for lab-type items:
* ``normalized``: any reported result equals ``measured`` (the paper's label definition).
* ``literal``: gold is compared as released, for example ``"97%"`` (the script run as-is).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Literal

import numpy as np
from pydantic import BaseModel
from sklearn.metrics import f1_score

from crf_extraction.data.loader import normalize_label
from crf_extraction.schema import (
    MEASURED, UNKNOWN, ClinicalNote, CRFItem, ItemPrediction, NotePrediction,
)
from crf_extraction.uncertainty import expected_calibration_error

LabelView = Literal["normalized", "literal"]


class Counts(BaseModel):
    """Micro counts over known values; a wrong known value is both a FP and a FN."""

    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        total = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / total if total else 0.0

    def add(self, gold: str, predicted: str) -> None:
        if gold == predicted:
            self.tp += gold != UNKNOWN
        else:
            self.fp += predicted != UNKNOWN
            self.fn += gold != UNKNOWN


class Report(BaseModel):
    notes: int
    macro_f1: float  # official metric
    note_scores: list[float]  # one macro-F1 per note, for paired comparisons
    known_precision: float
    known_recall: float
    known_f1: float
    accuracy: float
    grounded_rate: float | None  # share of known predictions with an exact note span
    calibration_error: float | None
    by_kind: dict[str, dict[str, float]]


class Comparison(BaseModel):
    """Paired difference between two systems on the same notes (positive = first is better)."""

    difference: float
    ci_low: float
    ci_high: float
    better: int
    worse: int


def paired_bootstrap(
    first: list[float], second: list[float], resamples: int = 10_000, seed: int = 0
) -> Comparison:
    """95% percentile interval of the mean difference, resampling notes with replacement."""
    if len(first) != len(second) or not first:
        raise ValueError(f"cannot pair {len(first)} with {len(second)} note scores")
    diff = np.asarray(first) - np.asarray(second)
    picks = np.random.default_rng(seed).integers(len(diff), size=(resamples, len(diff)))
    low, high = np.percentile(diff[picks].mean(axis=1), [2.5, 97.5])
    return Comparison(
        difference=float(diff.mean()),
        ci_low=float(low),
        ci_high=float(high),
        better=int((diff > 1e-12).sum()),
        worse=int((diff < -1e-12).sum()),
    )


def submitted_value(prediction: ItemPrediction, view: LabelView) -> str:
    if view == "literal" and prediction.value == MEASURED:
        return prediction.raw_value or MEASURED
    return prediction.value


def note_macro_f1(gold: list[str], predicted: list[str]) -> float:
    return float(f1_score(gold, predicted, average="macro", zero_division=0))


def aligned_labels(
    note: ClinicalNote, prediction: NotePrediction, items: list[CRFItem], view: LabelView
) -> tuple[list[str], list[str]]:
    """Gold and predicted labels in official item order; refuses incomplete predictions."""
    if note.document_id != prediction.document_id:
        raise ValueError(f"{prediction.document_id} does not match {note.document_id}")
    predicted = {p.item: p for p in prediction.predictions}
    missing = [i.name for i in items if i.name not in predicted]
    if missing:
        raise ValueError(f"{note.document_id}: {len(missing)} items missing, e.g. {missing[0]!r}")
    gold = note.gold()
    return (
        [normalize_label(i, gold[i.name]) if view == "normalized" else gold[i.name] for i in items],
        [submitted_value(predicted[i.name], view) for i in items],
    )


def evaluate(
    notes: list[ClinicalNote],
    predictions: list[NotePrediction],
    items: list[CRFItem],
    view: LabelView = "normalized",
) -> Report:
    if len(notes) != len(predictions) or not notes:
        raise ValueError(f"{len(notes)} notes but {len(predictions)} predictions")
    scores, correct = [], 0
    total, by_kind = Counts(), defaultdict(Counts)
    known = grounded = 0
    confidence, hit = [], []
    for note, prediction in zip(notes, predictions):
        gold, predicted = aligned_labels(note, prediction, items, view)
        scores.append(note_macro_f1(gold, predicted))
        by_name = {p.item: p for p in prediction.predictions}
        for item, g, p in zip(items, gold, predicted):
            correct += g == p
            total.add(g, p)
            by_kind[item.kind.value].add(g, p)
            detail = by_name[item.name]
            if p != UNKNOWN:
                known += 1
                quote = detail.evidence_quote
                span = note.clinical_note[detail.evidence_start or 0 : detail.evidence_end or 0]
                grounded += bool(quote) and span == quote
                if detail.confidence is not None:
                    confidence.append(detail.confidence)
                    hit.append(g == p)
    return Report(
        notes=len(notes),
        macro_f1=sum(scores) / len(scores),
        note_scores=scores,
        known_precision=total.precision,
        known_recall=total.recall,
        known_f1=total.f1,
        accuracy=correct / (len(notes) * len(items)),
        grounded_rate=grounded / known if known else None,
        calibration_error=expected_calibration_error(confidence, hit) if confidence else None,
        by_kind={
            k: {"precision": c.precision, "recall": c.recall, "f1": c.f1, "support": c.tp + c.fn}
            for k, c in sorted(by_kind.items())
        },
    )
