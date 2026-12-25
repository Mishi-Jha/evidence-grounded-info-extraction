"""Typed objects that every pipeline stage exchanges.

The official dataset has one record per note: ``document_id``, ``clinical_note`` and
``annotations`` (134 ``{item, ground_truth}`` pairs in a fixed order).
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator

UNKNOWN = "unknown"
MEASURED = "measured"


class ItemKind(str, Enum):
    """Label-space family of an item; prompts and validation rules depend on it."""

    BINARY = "binary"  # y / n
    TEST_RESULT = "test_result"  # pos / neg
    CERTAINTY = "certainty"  # certainly / possibly / certainly not ...
    MEASUREMENT = "measurement"  # measured
    CATEGORICAL = "categorical"  # vital-sign ranges, mobility, consciousness ...


class CRFItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    options: tuple[str, ...]

    @model_validator(mode="after")
    def _has_unknown(self) -> CRFItem:
        if UNKNOWN not in self.options:
            raise ValueError(f"item {self.name!r} must allow {UNKNOWN!r}")
        if len(set(self.options)) != len(self.options) or len(self.options) < 2:
            raise ValueError(f"item {self.name!r} needs at least two distinct options")
        return self

    @property
    def known_options(self) -> tuple[str, ...]:
        return tuple(o for o in self.options if o != UNKNOWN)

    @property
    def kind(self) -> ItemKind:
        known = set(self.known_options)
        if known == {"y", "n"}:
            return ItemKind.BINARY
        if known == {"pos", "neg"}:
            return ItemKind.TEST_RESULT
        if known == {MEASURED}:
            return ItemKind.MEASUREMENT
        if any(o.startswith("certainly") for o in known):
            return ItemKind.CERTAINTY
        return ItemKind.CATEGORICAL


class Annotation(BaseModel):
    item: str
    ground_truth: str


class ClinicalNote(BaseModel):
    document_id: str
    clinical_note: str
    # None when a dataset ships without labels.
    annotations: list[Annotation] | None = None

    @property
    def patient_id(self) -> str:
        """HF ids are ``<patient>_<lang>``; the official reference uses ``<patient>``."""
        return self.document_id.rsplit("_", 1)[0]

    def gold(self) -> dict[str, str]:
        return {a.item: a.ground_truth for a in self.annotations or []}


class Segment(BaseModel):
    """A sentence-like piece of a note. ``note[start:end] == text`` always holds."""

    model_config = ConfigDict(frozen=True)

    index: int
    start: int
    end: int
    text: str
    section: str | None = None


class Evidence(BaseModel):
    segment: Segment
    score: float


class ItemPrediction(BaseModel):
    """One filled CRF item, with the information needed to audit it."""

    item: str
    value: str = UNKNOWN
    # Literal text for "measured" items (e.g. "97%"); the released gold stores this.
    raw_value: str | None = None
    evidence_quote: str | None = None
    evidence_start: int | None = None
    evidence_end: int | None = None
    # Model probability per option, and that of the chosen value.
    probabilities: dict[str, float] = Field(default_factory=dict)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    # Machine-readable trail of what changed the value: "no_evidence", "low_confidence", ...
    flags: list[str] = Field(default_factory=list)
    raw_output: str | None = None

    def rejected(self, flag: str) -> ItemPrediction:
        """Copy that abstains, keeping everything else for error analysis."""
        return self.model_copy(
            update={"value": UNKNOWN, "raw_value": None, "flags": [*self.flags, flag]}
        )


class NotePrediction(BaseModel):
    document_id: str
    predictions: list[ItemPrediction]
