"""Split raw emergency-department notes into evidence segments with exact offsets.

The note itself is never modified. Cleaning happens only in :func:`normalize_for_search`,
whose output is used for matching and embedding, never shown as evidence.
"""

from __future__ import annotations

import re
import unicodedata

from crf_extraction.schema import Segment

# Header aliases (English / Italian) -> canonical section name.
_SECTIONS = {
    "triage": ("triage",),
    "history": (
        "past medical history", "medical history", "past surgical history", "pmh", "history",
        "anamnesi", "anamnesi patologica remota", "apr", "comorbidities", "comorbidita",
    ),
    "present_illness": (
        "recent medical history", "history of present illness", "present illness", "hpi",
        "anamnesi patologica prossima", "app", "reason for admission", "motivo di accesso",
    ),
    "therapy": (
        "therapy", "home therapy", "medications", "drugs", "current therapy", "td", "terapia",
        "terapia domiciliare", "terapia in atto", "farmaci",
    ),
    "allergies": ("allergies", "allergy", "allergie", "allergia"),
    "exam": (
        "medical assessment", "physical examination", "objective examination", "examination",
        "neurological examination", "cardiac examination", "pulmonary examination",
        "abdominal examination", "esame obiettivo", "eo", "eon", "valutazione medica",
    ),
    "tests": (
        "blood tests", "laboratory tests", "tests", "abg", "ega", "ecg", "ct scan", "chest x-ray",
        "esami ematici", "ee", "esami", "tc", "rx torace",
    ),
    "conclusions": (
        "conclusions", "conclusion", "diagnosis", "recommendation", "recommendations",
        "conclusioni", "diagnosi", "indicazioni",
    ),
}
_ALIAS = {alias: name for name, aliases in _SECTIONS.items() for alias in aliases}
_HEADER = re.compile(r"^[\s\-•*]*(?P<head>[^\W\d][^:\n]{0,45}?)\s*:")
# End of sentence: .;!? plus whitespace then something that can start a sentence. A dot
# after one or two letters ("n.", "Dr.", "ca.") is treated as an abbreviation.
_BOUNDARY = re.compile(r"(?:(?<=[;!?])|(?<=\w{3}\.)|(?<=[)\]%\d]\.))\s+(?=[^\s.,;:])")


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def normalize_for_search(text: str) -> str:
    """Lower-case, strip accents, unify quotes and collapse whitespace."""
    folded = _fold(text.replace("’", "'").replace("`", "'")).lower()
    return re.sub(r"\s+", " ", folded).strip()


def detect_section(line: str) -> str | None:
    match = _HEADER.match(line)
    return _ALIAS.get(normalize_for_search(match["head"])) if match else None


def segment_note(note: str, max_chars: int = 300) -> list[Segment]:
    """Split on line breaks, then sentence ends, then (for run-on text) on spaces."""
    segments: list[Segment] = []
    section: str | None = None
    line_start = 0
    for line in note.splitlines(keepends=True):
        section = detect_section(line) or section
        cuts = [0, *(m.end() for m in _BOUNDARY.finditer(line)), len(line)]
        for a, b in zip(cuts, cuts[1:]):
            for start, end in _wrap(line, a, b, max_chars):
                text = line[start:end]
                start += len(text) - len(text.lstrip())
                text = text.strip()
                if any(c.isalnum() for c in text):
                    absolute = line_start + start
                    segments.append(
                        Segment(
                            index=len(segments),
                            start=absolute,
                            end=absolute + len(text),
                            text=text,
                            section=section,
                        )
                    )
        line_start += len(line)
    return segments


def _wrap(line: str, start: int, end: int, limit: int):
    while end - start > limit:
        cut = line.rfind(" ", start + 1, start + limit)
        cut = cut if cut > start else start + limit
        yield start, cut
        start = cut
    yield start, end
