"""Deterministic checks of model predictions against the note.

Every change is recorded in ``ItemPrediction.flags``:

* ``invalid_option`` / ``ungrounded``: value not allowed, or the quote is not in the note.
* ``no_measurement``: "measured" claimed, but the evidence holds no result for that test.
* ``range_rule``: a vital sign was categorised from its number, overriding the model.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from crf_extraction.preprocessing import segment_note
from crf_extraction.retrieval.knowledge import ItemKnowledge
from crf_extraction.schema import CRFItem, ItemKind, ItemPrediction, Segment

_NUM = r"(\d{1,3}(?:[.,]\d+)?)"
_SEP = r"[\s:=.]{0,3}"


def _low_mid_high(low: float, high: float, labels: tuple[str, str, str]) -> Callable[..., str]:
    return lambda x: labels[0] if x < low else labels[2] if x > high else labels[1]


def _pressure(systolic: float, diastolic: float) -> str:
    # Strict: in train, clinicians labelled 140/85 and 130/90 as normotensive.
    if systolic > 140 or diastolic > 90:
        return "hypertensive"
    return "hypotensive" if systolic < 90 else "normotensive"


# item -> (pattern, plausible range of the first number, category function).
# Standard adult cut-offs; the CRF release does not publish its own.
_VITALS: dict[str, tuple[re.Pattern[str], tuple[float, float], Callable[..., str]]] = {
    "blood pressure": (
        re.compile(rf"\b(?:bp|abp|pa|pao|blood pressure|pressione arteriosa){_SEP}(\d{{2,3}})\s*/\s*(\d{{2,3}})", re.I),
        (50, 280),
        _pressure,
    ),
    "heart rate": (
        re.compile(rf"\b(?:hr|fc|heart rate|frequenza cardiaca|pulse rate){_SEP}{_NUM}", re.I),
        (25, 250),
        _low_mid_high(60, 100, ("bradycardic", "normocardic", "tachycardic")),
    ),
    "respiratory rate": (
        re.compile(rf"\b(?:rr|fr|rf|respiratory rate|frequenza respiratoria){_SEP}{_NUM}", re.I),
        (4, 70),
        _low_mid_high(12, 20, ("bradypneic", "eupneic", "tachypneic")),
    ),
    "body temperature": (
        re.compile(rf"\b(?:t|tc|temp|temperature|temperatura){_SEP}{_NUM}", re.I),
        (30, 43),
        _low_mid_high(35, 37.5, ("hypothermic", "normothermic", "hyperthermic")),
    ),
}

# A reported result: a number (with optional comparison and percent) or "within limits".
_RESULT = re.compile(
    r"(?:[<>]\s*)?\d[\d.,]*(?:\s*%)?|\bn\.?\s?n\.?|\bneg\w*|\bpos\w*|\bnormal\w*|\bnorma\b|\bok\b", re.I
)
_RESULT_WINDOW = 25  # characters allowed between the test name and its result


def vital_from_number(item_name: str, segments: list[Segment]) -> tuple[str, Segment] | None:
    """Category of the first plausible reading in the note, if the item is a vital sign."""
    if item_name not in _VITALS:
        return None
    pattern, (low, high), categorise = _VITALS[item_name]
    for segment in segments:
        for match in pattern.finditer(segment.text):
            numbers = [float(g.replace(",", ".")) for g in match.groups()]
            if low <= numbers[0] <= high:
                return categorise(*numbers), segment
    return None


def measurement_text(text: str, knowledge: ItemKnowledge) -> str | None:
    """Literal result following a mention of the test: "SpO2 97% aa" -> "97%"."""
    if knowledge.pattern is None:
        return None
    for cue in knowledge.pattern.finditer(text.lower()):
        result = _RESULT.search(text, cue.end(), cue.end() + _RESULT_WINDOW)
        if result:
            return result.group().strip(" .,")
    return None


def apply_vital_rule(prediction: ItemPrediction, item: CRFItem, note: str) -> ItemPrediction | None:
    """Prediction with the category computed from the note's number; None if no rule applies."""
    vital = vital_from_number(item.name, segment_note(note)) if item.name in _VITALS else None
    if vital is None:
        return None
    value, segment = vital
    if value == prediction.value:
        return prediction
    return prediction.model_copy(
        update={
            "value": value,
            "evidence_quote": segment.text,
            "evidence_start": segment.start,
            "evidence_end": segment.end,
            "confidence": None,  # the model's probability no longer applies
            "flags": [*prediction.flags, "range_rule"],
        }
    )


def validate(
    prediction: ItemPrediction, item: CRFItem, knowledge: ItemKnowledge, note: str
) -> ItemPrediction:
    if prediction.value not in item.options:
        return prediction.rejected("invalid_option")

    ruled = apply_vital_rule(prediction, item, note)
    if ruled is not None:
        return ruled
    if prediction.value not in item.known_options:
        return prediction

    quote = prediction.evidence_quote
    if not quote or note[prediction.evidence_start : prediction.evidence_end] != quote:
        return prediction.rejected("ungrounded")
    if item.kind is ItemKind.MEASUREMENT:
        literal = measurement_text(quote, knowledge)
        if literal is None:
            return prediction.rejected("no_measurement")
        return prediction.model_copy(update={"raw_value": literal})
    return prediction
