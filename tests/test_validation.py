import pytest

from crf_extraction.preprocessing import segment_note
from crf_extraction.retrieval.knowledge import load_knowledge
from crf_extraction.schema import CRFItem, ItemPrediction
from crf_extraction.validation import measurement_text, validate, vital_from_number

K = load_knowledge()
HR = CRFItem(name="heart rate", options=("bradycardic", "normocardic", "tachycardic", "unknown"))
SPO2 = CRFItem(name="spo2", options=("measured", "unknown"))
PAIN = CRFItem(name="chest pain", options=("y", "n", "unknown"))


def grounded(item, value, note, quote):
    start = note.index(quote)
    return ItemPrediction(
        item=item.name, value=value, evidence_quote=quote, evidence_start=start,
        evidence_end=start + len(quote), confidence=0.8,
    )


@pytest.mark.parametrize(
    "item, text, want",
    [
        ("blood pressure", "BP 120/80 mmHg", "normotensive"),
        ("blood pressure", "PA: 150/70", "hypertensive"),
        ("blood pressure", "BP 85/50", "hypotensive"),
        ("blood pressure", "BP 140/90", "normotensive"),
        ("heart rate", "HR80 bpm", "normocardic"),
        ("heart rate", "FC 115 R", "tachycardic"),
        ("respiratory rate", "RR 26", "tachypneic"),
        ("respiratory rate", "RF 12 breaths/min", "eupneic"),
        ("body temperature", "TC 38,4", "hyperthermic"),
        ("body temperature", "T 36", "normothermic"),
        ("body temperature", "CT 64 slices, T 4 lesion", None),  # implausible number
        ("heart rate", "regular", None),
        ("chest pain", "HR 80", None),  # not a vital sign
    ],
)
def test_vitals(item, text, want):
    got = vital_from_number(item, segment_note(text))
    assert (got[0] if got else None) == want


@pytest.mark.parametrize(
    "item, text, want",
    [
        ("spo2", "SpO2: 97% on room air", "97%"),
        ("hemoglobin", "WBC 9.1, Hb 12.3, PLT 200", "12.3"),
        ("platelets", "Hb 12.3, PLT 200", "200"),
        ("c-reactive protein", "Emocromo, PCR n.n.", "n.n"),
        ("hemoglobin", "Hb to be repeated tomorrow", None),
        ("spo2", "no cue 97%", None),
    ],
)
def test_measurement_text(item, text, want):
    assert measurement_text(text, K[item]) == want


def test_range_rule_overrides_and_regrounds():
    note = "Alert.\nHR 120 bpm"
    p = validate(grounded(HR, "normocardic", note, "Alert."), HR, K["heart rate"], note)
    assert (p.value, p.evidence_quote, p.confidence, p.flags) == ("tachycardic", "HR 120 bpm", None, ["range_rule"])


def test_agreeing_vital_is_untouched():
    note = "HR 80"
    p = grounded(HR, "normocardic", note, "HR 80")
    assert validate(p, HR, K["heart rate"], note) == p


def test_ungrounded_and_invalid_are_rejected():
    note = "Chest pain since yesterday"
    ok = grounded(PAIN, "y", note, note)
    assert validate(ok, PAIN, K["chest pain"], note) == ok
    assert validate(ok, PAIN, K["chest pain"], "other note").flags == ["ungrounded"]
    assert validate(ItemPrediction(item="chest pain", value="y"), PAIN, K["chest pain"], note).value == "unknown"
    bad = ok.model_copy(update={"value": "maybe"})
    assert validate(bad, PAIN, K["chest pain"], note).flags == ["invalid_option"]


def test_measured_needs_a_result():
    note = "SpO2 95%. Saturation to be checked"
    p = validate(grounded(SPO2, "measured", note, "SpO2 95%."), SPO2, K["spo2"], note)
    assert (p.value, p.raw_value) == ("measured", "95%")
    q = validate(grounded(SPO2, "measured", note, "Saturation to be checked"), SPO2, K["spo2"], note)
    assert (q.value, q.flags) == ("unknown", ["no_measurement"])


def test_unknown_passes_through():
    p = ItemPrediction(item="chest pain")
    assert validate(p, PAIN, K["chest pain"], "x") == p
