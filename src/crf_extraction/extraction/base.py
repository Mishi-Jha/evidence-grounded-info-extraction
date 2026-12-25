"""Common interface of all extraction approaches."""

from __future__ import annotations

from collections.abc import Iterator, Set
from typing import Protocol

from crf_extraction.schema import ClinicalNote, ItemPrediction

Done = Set[tuple[str, str]]  # (document_id, item) pairs that already have a prediction


class Extractor(Protocol):
    def extract(
        self, notes: list[ClinicalNote], done: Done = frozenset()
    ) -> Iterator[tuple[str, ItemPrediction]]:
        """Yield one prediction per (note, item), skipping ``done`` so runs can resume."""
        ...
