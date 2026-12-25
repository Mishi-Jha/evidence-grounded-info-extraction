"""Proposed approach: retrieve evidence, then fill the item only from that evidence.

The model answers with a small JSON object, ``{"evidence": 2, "value": "y"}``. Both fields
are chosen from closed sets by scoring, not by free generation, so that:

* the output always parses and the value is always a valid option;
* the evidence is a pointer to a note segment, so a quote cannot be hallucinated;
* every item gets a probability distribution, which drives abstention.

This module stores the model's own answer. Abstention and validation run afterwards
(:mod:`crf_extraction.postprocess`), so they can be tuned and ablated without new LLM calls.
"""

from __future__ import annotations

from collections.abc import Iterator

from crf_extraction.extraction.base import Done
from crf_extraction.llm.base import LLMBackend, Message
from crf_extraction.retrieval.knowledge import ItemKnowledge
from crf_extraction.retrieval.retriever import EvidenceRetriever
from crf_extraction.schema import UNKNOWN, ClinicalNote, CRFItem, Evidence, ItemKind, ItemPrediction

SYSTEM_PROMPT = """You fill in one item of a clinical Case Report Form for an emergency patient.
Notes are in English or Italian. Use only the numbered evidence, never outside assumptions.
Answer with JSON: {"evidence": <number of the evidence that answers the item, or 0 if none does>, "value": "<one valid value>"}
Most items are not answered by the note. If the evidence is about something else, answer {"evidence": 0, "value": "unknown"}.

Example
Evidence:
[1] Denies fever. Skin warm.
[2] Lungs: crackles at both bases.
Item: vomiting
Valid values: y, n, unknown
Answer: {"evidence": 0, "value": "unknown"}

Example
Evidence:
[1] No nausea or vomiting today.
Item: vomiting
Valid values: y, n, unknown
Answer: {"evidence": 1, "value": "n"}

Example
Evidence:
[1] Smoker, 20 cigarettes a day.
[2] Vomited twice this morning.
Item: vomiting
Valid values: y, n, unknown
Answer: {"evidence": 2, "value": "y"}"""

_VALUE_HELP = {
    ItemKind.BINARY: "y = stated or clearly present; n = explicitly denied, absent or normal",
    ItemKind.TEST_RESULT: "pos = test positive; neg = test negative",
    ItemKind.CERTAINTY: "certainly = stated as a fact; possibly = suspected; certainly not = excluded",
    ItemKind.MEASUREMENT: "measured = a result is reported",
    ItemKind.CATEGORICAL: "",
}


def build_messages(
    item: CRFItem, knowledge: ItemKnowledge, evidence: list[Evidence]
) -> list[Message]:
    lines = [
        f"[{i}] " + (f"({e.segment.section}) " if e.segment.section else "") + e.segment.text
        for i, e in enumerate(evidence, start=1)
    ]
    help_text = _VALUE_HELP[item.kind]
    user = "\n".join(
        [
            "Evidence:",
            *lines,
            f"Item: {item.name}",
            f"Meaning: {knowledge.description}",
            f"Valid values: {', '.join(item.options)}" + (f" ({help_text})" if help_text else ""),
        ]
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


class EvidenceGroundedExtractor:
    def __init__(self, retriever: EvidenceRetriever, backend: LLMBackend):
        self.retriever = retriever
        self.backend = backend

    def fill(self, item: CRFItem, knowledge: ItemKnowledge, evidence: list[Evidence]) -> ItemPrediction:
        if not evidence:
            return ItemPrediction(item=item.name, flags=["no_evidence"])
        # Document order reads naturally and hides the retriever's ranking from the model.
        evidence = sorted(evidence, key=lambda e: e.segment.start)
        messages = build_messages(item, knowledge, evidence)
        pointers = [str(i) for i in range(len(evidence) + 1)]
        p_pointer = self.backend.choose(messages, '{"evidence": ', pointers, ",")
        best = max(pointers[1:], key=p_pointer.__getitem__)
        p_value = self.backend.choose(
            messages, f'{{"evidence": {best}, "value": "', item.options, '"'
        )
        # A known value needs supporting evidence: P(v) = P(some evidence) * P(v | best one).
        supported = 1.0 - p_pointer["0"]
        probabilities = {v: supported * p_value[v] for v in item.known_options}
        probabilities[UNKNOWN] = max(0.0, 1.0 - sum(probabilities.values()))
        value = max(probabilities, key=probabilities.__getitem__)
        segment = evidence[int(best) - 1].segment
        return ItemPrediction(
            item=item.name,
            value=value,
            evidence_quote=segment.text,
            evidence_start=segment.start,
            evidence_end=segment.end,
            probabilities=probabilities,
            confidence=min(1.0, probabilities[value]),
        )

    def extract(
        self, notes: list[ClinicalNote], done: Done = frozenset()
    ) -> Iterator[tuple[str, ItemPrediction]]:
        for note in notes:
            todo = [
                (item, k)
                for item, k in zip(self.retriever.items, self.retriever.knowledge)
                if (note.document_id, item.name) not in done
            ]
            if not todo:
                continue
            evidence = self.retriever.retrieve(note.clinical_note)
            for item, knowledge in todo:
                yield note.document_id, self.fill(item, knowledge, evidence[item.name])
