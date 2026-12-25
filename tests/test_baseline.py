import pytest

from crf_extraction.extraction.baseline import (
    SYSTEM_PROMPT, AllUnknownExtractor, BaselineExtractor, parse_answer,
)
from crf_extraction.llm.base import ScriptedBackend
from crf_extraction.schema import ClinicalNote, CRFItem

SPO2 = CRFItem(name="spo2", options=("measured", "unknown"))
PAIN = CRFItem(name="chest pain", options=("y", "n", "unknown"))
CHRONIC = ("certainly chronic", "possibly chronic", "certainly not chronic", "unknown")


def note(i, text, pain, spo2):
    ann = [{"item": "spo2", "ground_truth": spo2}, {"item": "chest pain", "ground_truth": pain}]
    return ClinicalNote(document_id=f"{i}_en", clinical_note=text, annotations=ann)


TRAIN = [note(1, "T1", "unknown", "unknown"), note(2, "T2", "unknown", "97%"), note(3, "T3", "n", "unknown")]


@pytest.mark.parametrize(
    "text, options, want",
    [
        ("y", PAIN.options, "y"),
        (" 'Unknown'. ", PAIN.options, "unknown"),
        ("The value is certainly not chronic", CHRONIC, "certainly not chronic"),
        ("certainly chronic or possibly chronic", CHRONIC, None),
        ("yes there is a problem", PAIN.options, None),
        ("a normal finding", ("A", "V", "P", "unknown"), None),
        ("", PAIN.options, None),
    ],
)
def test_parse_answer(text, options, want):
    assert parse_answer(text, options) == want


def test_prompt_is_two_shot_with_same_item():
    ex = BaselineExtractor([SPO2, PAIN], TRAIN, ScriptedBackend())
    m = ex.messages(note(9, "TARGET", "y", "95%"), SPO2)
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert m[0]["content"] == SYSTEM_PROMPT
    # Known example first, literal value normalised to the official option.
    assert "T2" in m[1]["content"] and m[2]["content"] == "measured" and m[4]["content"] == "unknown"
    assert "TARGET" in m[5]["content"] and "Fill this item: spo2" in m[5]["content"]
    assert "95%" not in str(m)  # the target's label never leaks into the prompt


def test_extract_flags_unparseable_and_resumes():
    backend = ScriptedBackend(generate=lambda m: "n" if "chest pain" in m[-1]["content"] else "97%")
    ex = BaselineExtractor([SPO2, PAIN], TRAIN, backend)
    got = {(d, p.item): p for d, p in ex.extract(TRAIN[:2], done={("1_en", "spo2")})}
    assert set(got) == {("2_en", "spo2"), ("1_en", "chest pain"), ("2_en", "chest pain")}
    assert got["2_en", "spo2"].flags == ["unparseable"] and got["2_en", "spo2"].value == "unknown"
    assert got["1_en", "chest pain"].value == "n"


def test_all_unknown():
    assert all(p.value == "unknown" for _, p in AllUnknownExtractor([SPO2, PAIN]).extract(TRAIN))
