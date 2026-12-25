"""Shared-task baseline: 2-shot, one prompt per item, full note, free-text answer.

Prompts are copied from appendix A.2 of the overview paper. The paper says the two examples
come from the training set and concern the target item, but not how they are picked. Here:
one example with a known value (if train has one), the rest with ``unknown``.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from crf_extraction.data.loader import normalize_label
from crf_extraction.extraction.base import Done
from crf_extraction.llm.base import LLMBackend, Message
from crf_extraction.schema import UNKNOWN, ClinicalNote, CRFItem, ItemPrediction

SYSTEM_PROMPT = (
    "You are a helpful medical assistant that extracts information in clinical notes based on "
    "patient history. Items must be filled with one of the valid values. If the information is "
    "not explicitly stated in the clinical note, answer 'unknown'."
)
USER_PROMPT = (
    "Here is the patient history: <<<{clinical_note}>>>\n"
    "Fill this item: {item}\n"
    "Valid values are: {valid_values}"
)


def parse_answer(text: str, options: tuple[str, ...]) -> str | None:
    """Exact option, else the only option mentioned as whole words, else None."""
    clean = text.strip().strip("\"'`.<>* \n").lower()
    lowered = {o.lower(): o for o in options}
    if clean in lowered:
        return lowered[clean]
    found = []
    rest = clean
    for option in sorted(lowered, key=len, reverse=True):
        # One-letter options ("A", "y") are too ambiguous to search for inside a sentence.
        if len(option) > 1:
            rest, hits = re.subn(rf"(?<!\w){re.escape(option)}(?!\w)", " ", rest)
            if hits:
                found.append(lowered[option])
    return found[0] if len(found) == 1 else None


class BaselineExtractor:
    def __init__(
        self,
        items: list[CRFItem],
        train_notes: list[ClinicalNote],
        backend: LLMBackend,
        shots: int = 2,
        max_new_tokens: int = 16,
    ):
        self.items = items
        self.backend = backend
        self.max_new_tokens = max_new_tokens
        self.train = train_notes
        self.shots = shots

    def examples(self, item: CRFItem) -> list[tuple[ClinicalNote, str]]:
        labelled = [(n, normalize_label(item, n.gold()[item.name])) for n in self.train]
        known = [x for x in labelled if x[1] != UNKNOWN]
        unknown = [x for x in labelled if x[1] == UNKNOWN]
        return (known[:1] + unknown + known[1:])[: self.shots]

    def messages(self, note: ClinicalNote, item: CRFItem) -> list[Message]:
        def user(n: ClinicalNote) -> Message:
            text = USER_PROMPT.format(
                clinical_note=n.clinical_note, item=item.name, valid_values=", ".join(item.options)
            )
            return {"role": "user", "content": text}

        messages: list[Message] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for example, answer in self.examples(item):
            messages += [user(example), {"role": "assistant", "content": answer}]
        return [*messages, user(note)]

    def extract(
        self, notes: list[ClinicalNote], done: Done = frozenset()
    ) -> Iterator[tuple[str, ItemPrediction]]:
        # Item-major order: the few-shot prefix is constant per item, so the backend's
        # prefix cache only has to process each new note.
        for item in self.items:
            for note in notes:
                if (note.document_id, item.name) in done:
                    continue
                raw = self.backend.generate(self.messages(note, item), self.max_new_tokens)
                value = parse_answer(raw, item.options)
                yield note.document_id, ItemPrediction(
                    item=item.name,
                    value=value or UNKNOWN,
                    raw_output=raw,
                    flags=[] if value else ["unparseable"],
                )


class AllUnknownExtractor:
    """Trivial floor: shows how much of a score comes from ``unknown`` alone."""

    def __init__(self, items: list[CRFItem]):
        self.items = items

    def extract(self, notes, done: Done = frozenset()):
        for note in notes:
            for item in self.items:
                if (note.document_id, item.name) not in done:
                    yield note.document_id, ItemPrediction(item=item.name)
