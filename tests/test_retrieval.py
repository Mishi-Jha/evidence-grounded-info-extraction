import numpy as np
import pytest

from crf_extraction.retrieval.embedder import HashingEmbedder
from crf_extraction.retrieval.knowledge import ItemKnowledge, knowledge_for, load_knowledge
from crf_extraction.retrieval.retriever import EvidenceRetriever, RetrievalConfig
from crf_extraction.schema import CRFItem

NAMES = ["spo2", "pregnancy", "body temperature", "chest pain", "history of allergy"]
ITEMS = [CRFItem(name=n, options=("y", "n", "unknown")) for n in NAMES]


@pytest.fixture(scope="module")
def retriever():
    # Cues only: the hashing embedder has no semantics.
    return EvidenceRetriever(ITEMS, HashingEmbedder(), RetrievalConfig(min_dense=2.0))


def test_finds_cued_segment_and_abstains_without_evidence(retriever):
    note = "Alert. Sat 95% on room air.\nAllergies: none known\nT 36.4"
    got = retriever.retrieve(note)
    assert got["spo2"][0].segment.text == "Sat 95% on room air."
    assert got["body temperature"][0].segment.text == "T 36.4"
    assert got["pregnancy"] == [] and got["chest pain"] == []


def test_italian_and_accents(retriever):
    got = retriever.retrieve("Allergìe: non note. Nega dolore toracico. SpO2 97% in aa")
    assert got["history of allergy"] and got["chest pain"] and got["spo2"]


def test_empty_note(retriever):
    assert all(v == [] for v in retriever.retrieve("  \n").values())


def test_top_k_and_ordering():
    r = EvidenceRetriever(ITEMS, HashingEmbedder(), RetrievalConfig(top_k=2, min_dense=2.0))
    ev = r.retrieve("Sat 95%\nSpO2 96%\nsaturation 97%\nnothing")["spo2"]
    assert len(ev) == 2 and ev[0].score >= ev[1].score


def test_dense_scores_match_brute_force(retriever):
    from crf_extraction.preprocessing import segment_note

    segments = segment_note("chest pain today\nsat 95%\nno allergies known")
    expected = retriever.queries @ retriever.embedder.encode([s.text for s in segments]).T
    np.testing.assert_allclose(retriever._dense_scores(segments), expected, atol=1e-5)


@pytest.mark.parametrize(
    "item, text, hit",
    [
        ("spo2", "SpO2: 98%", True),
        ("body temperature", "TC 36.1", True),
        ("body temperature", "trauma", False),  # "t" must be a whole word
        ("blood potassium", "K+ 4.1", True),
        ("foreign body in the airways", "a patient", False),
        ("foreign body in the airways", "A: clear airways", True),
        ("heart rate", "HR80 bpm", True),  # no space between label and value
        ("improvement of dyspnea", "improved  dyspnoea", True),
    ],
)
def test_cue_matching(item, text, hit):
    assert bool(load_knowledge()[item].match(text)) is hit


def test_unknown_item_falls_back_to_its_name():
    k = knowledge_for(CRFItem(name="Night sweats", options=("y", "unknown")), {})
    assert isinstance(k, ItemKnowledge) and k.match("reports night sweats")


@pytest.mark.data
def test_knowledge_covers_official_items(official_items):
    assert set(load_knowledge()) == {i.name for i in official_items}
