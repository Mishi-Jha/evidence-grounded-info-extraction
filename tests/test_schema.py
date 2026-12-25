import pytest
from pydantic import ValidationError

from crf_extraction.schema import ClinicalNote, CRFItem, ItemKind, ItemPrediction


@pytest.mark.parametrize(
    "options, kind",
    [
        (("y", "n", "unknown"), ItemKind.BINARY),
        (("pos", "neg", "unknown"), ItemKind.TEST_RESULT),
        (("measured", "unknown"), ItemKind.MEASUREMENT),
        (("certainly active", "possibly active", "certainly not active", "unknown"), ItemKind.CERTAINTY),
        (("A", "V", "P", "unknown"), ItemKind.CATEGORICAL),
    ],
)
def test_item_kind(options, kind):
    item = CRFItem(name="x", options=options)
    assert item.kind is kind
    assert "unknown" not in item.known_options


@pytest.mark.parametrize("options", [("y", "n"), ("unknown",), ("y", "y", "unknown")])
def test_bad_options_rejected(options):
    with pytest.raises(ValidationError):
        CRFItem(name="x", options=options)


def test_patient_id_strips_language():
    assert ClinicalNote(document_id="1014081_en", clinical_note="").patient_id == "1014081"


def test_rejected_keeps_audit_trail():
    p = ItemPrediction(item="spo2", value="measured", raw_value="97%", evidence_quote="SpO2 97%")
    r = p.rejected("low_confidence")
    assert (r.value, r.raw_value, r.flags) == ("unknown", None, ["low_confidence"])
    assert r.evidence_quote == "SpO2 97%" and p.value == "measured"


def test_confidence_bounds():
    with pytest.raises(ValidationError):
        ItemPrediction(item="x", confidence=1.2)
