"""Item definitions and bilingual lexical cues (see ``knowledge.yaml``)."""

from __future__ import annotations

import re
from functools import cached_property
from importlib.resources import files

import yaml
from pydantic import BaseModel, ConfigDict

from crf_extraction.preprocessing import normalize_for_search
from crf_extraction.schema import CRFItem


class ItemKnowledge(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    cues: tuple[str, ...]

    @cached_property
    def pattern(self) -> re.Pattern[str] | None:
        if not self.cues:
            return None
        # Longest first so the reported match is the most specific cue.
        parts = [_cue_regex(c) for c in sorted(self.cues, key=len, reverse=True)]
        return re.compile(r"(?<![a-z0-9])(?:" + "|".join(parts) + ")")

    def match(self, text: str) -> re.Match[str] | None:
        return self.pattern.search(normalize_for_search(text)) if self.pattern else None


def _cue_regex(cue: str) -> str:
    # Each word may carry its own wildcard: "improve* dyspn*".
    words = []
    for word in normalize_for_search(cue).split():
        prefix = word.endswith("*")
        body = re.escape(word.rstrip("*"))
        words.append(body + (r"[a-z0-9]*" if prefix else r"(?![a-z])"))
    return r"\s+".join(words)


def load_knowledge() -> dict[str, ItemKnowledge]:
    raw = yaml.safe_load((files(__package__) / "knowledge.yaml").read_text(encoding="utf-8"))
    return {
        name: ItemKnowledge(name=name, description=v["q"], cues=tuple(map(str, v["cues"])))
        for name, v in raw.items()
    }


def knowledge_for(item: CRFItem, table: dict[str, ItemKnowledge]) -> ItemKnowledge:
    """Fall back to the bare item name so other CRFs work without a knowledge file."""
    return table.get(item.name) or ItemKnowledge(
        name=item.name, description=item.name, cues=(normalize_for_search(item.name),)
    )
