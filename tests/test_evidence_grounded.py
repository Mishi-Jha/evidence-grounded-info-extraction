import pytest

from crf_extraction.extraction.evidence_grounded import EvidenceGroundedExtractor
from crf_extraction.llm.base import ScriptedBackend
from crf_extraction.retrieval.embedder import HashingEmbedder
from crf_extraction.retrieval.retriever import EvidenceRetriever, RetrievalConfig
from crf_extraction.schema import ClinicalNote, CRFItem

ITEMS = [CRFItem(name=n, options=("y", "n", "unknown")) for n in ("chest pain", "pregnancy")]
NOTE = ClinicalNote(document_id="1_en", clinical_note="Alert.\nNo chest pain.\nLater mild chest pain.")


def build(choose):
    backend = ScriptedBackend(choose=choose)
    retriever = EvidenceRetriever(ITEMS, HashingEmbedder(), RetrievalConfig(min_dense=2.0))
    return EvidenceGroundedExtractor(retriever, backend), backend


def scripted(pointer, value):
    return lambda messages, prefix, options: pointer if options[0] == "0" else value


def test_pointer_becomes_exact_quote_and_joint_probability():
    ex, backend = build(scripted({"0": 0.2, "1": 0.1, "2": 0.7}, {"y": 0.9, "n": 0.1}))
    pain, pregnancy = [p for _, p in ex.extract([NOTE])]
    assert pain.value == "y" and pain.evidence_quote == "Later mild chest pain."
    assert NOTE.clinical_note[pain.evidence_start : pain.evidence_end] == pain.evidence_quote
    assert pain.probabilities == pytest.approx({"y": 0.72, "n": 0.08, "unknown": 0.2})
    assert pain.confidence == pytest.approx(0.72)
    # No evidence for pregnancy: answered without calling the model.
    assert pregnancy.value == "unknown" and pregnancy.flags == ["no_evidence"]
    assert len(backend.calls) == 2


def test_no_supporting_evidence_means_unknown():
    ex, _ = build(scripted({"0": 0.9, "1": 0.1}, {"y": 1.0}))
    pain = next(p for _, p in ex.extract([NOTE]))
    assert pain.value == "unknown" and pain.probabilities["y"] == pytest.approx(0.1)


def test_only_retrieved_evidence_is_in_the_prompt():
    ex, backend = build(scripted({"1": 1}, {"n": 1}))
    list(ex.extract([NOTE]))
    prompt = backend.calls[0][1][-1]["content"]
    assert "[1] No chest pain." in prompt and "Alert." not in prompt


def test_resume_skips_done():
    ex, backend = build(scripted({"1": 1}, {"n": 1}))
    done = {("1_en", "chest pain"), ("1_en", "pregnancy")}
    assert list(ex.extract([NOTE], done)) == [] and backend.calls == []
