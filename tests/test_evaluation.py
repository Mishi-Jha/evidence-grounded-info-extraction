"""Metric tests, including parity with the organisers' scorer.

Parity needs a clone of https://github.com/hltfbk/CRF-filling-CL4Health2026; point the
CRF_OFFICIAL_REPO environment variable at it. The repo has no licence, so it is not vendored.
"""

import importlib.util
import json
import os
import random
from pathlib import Path

import pytest

from crf_extraction.data.loader import load_notes
from crf_extraction.evaluation.metrics import evaluate, note_macro_f1
from crf_extraction.evaluation.submission import submission_lines, write_submission
from crf_extraction.schema import ClinicalNote, CRFItem, ItemPrediction, NotePrediction

ITEMS = [
    CRFItem(name="spo2", options=("measured", "unknown")),
    CRFItem(name="chest pain", options=("y", "n", "unknown")),
    CRFItem(name="pregnancy", options=("y", "n", "unknown")),
]


def gold(doc="1_en", *labels, text="SpO2 97%"):
    ann = [{"item": i.name, "ground_truth": g} for i, g in zip(ITEMS, labels)]
    return ClinicalNote(document_id=doc, clinical_note=text, annotations=ann)


def pred(doc, *preds):
    return NotePrediction(document_id=doc, predictions=preds)


def ip(i, value, **kw):
    return ItemPrediction(item=ITEMS[i].name, value=value, **kw)


def test_views_differ_only_for_measurements():
    notes = [gold("1_en", "97%", "y", "unknown")]
    preds = [pred("1_en", ip(0, "measured", raw_value="95%"), ip(1, "y"), ip(2, "unknown"))]
    assert evaluate(notes, preds, ITEMS).macro_f1 == 1
    literal = evaluate(notes, preds, ITEMS, view="literal")
    assert literal.macro_f1 == pytest.approx(0.5)  # labels 97%, 95%, y, unknown


def test_diagnostics():
    notes = [gold("1_en", "97%", "y", "unknown")]
    span = dict(evidence_quote="SpO2 97%", evidence_start=0, evidence_end=8)
    preds = [pred("1_en", ip(0, "measured", confidence=1.0, **span), ip(1, "n"), ip(2, "y"))]
    r = evaluate(notes, preds, ITEMS)
    assert (r.known_precision, r.known_recall) == (pytest.approx(1 / 3), pytest.approx(1 / 2))
    assert r.grounded_rate == pytest.approx(1 / 3) and r.calibration_error == 0
    assert r.by_kind["measurement"]["f1"] == 1


def test_macro_f1_is_per_note_average():
    a, b = ["unknown", "y"], ["unknown", "unknown"]
    assert note_macro_f1(a, b) == pytest.approx((2 / 3 + 0) / 2)


@pytest.mark.parametrize("bad", ["missing", "wrong_id", "count"])
def test_incomplete_predictions_are_refused(bad):
    notes = [gold("1_en", "unknown", "y", "n")]
    full = [ip(0, "unknown"), ip(1, "y"), ip(2, "n")]
    preds = {
        "missing": [pred("1_en", *full[:2])],
        "wrong_id": [pred("2_en", *full)],
        "count": [],
    }[bad]
    with pytest.raises(ValueError):
        evaluate(notes, preds, ITEMS)


def test_submission_format(tmp_path):
    preds = [pred("1_en", ip(2, "n"), ip(0, "measured", raw_value="97%"), ip(1, "y"))]
    path = write_submission(tmp_path / "s.jsonl", preds, ITEMS, "literal")
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record == {
        "document_id": "1_en",
        "predictions": [
            {"item": "spo2", "prediction": "97%"},
            {"item": "chest pain", "prediction": "y"},
            {"item": "pregnancy", "prediction": "n"},
        ],
    }
    assert path.with_suffix(".zip").exists()


@pytest.mark.data
@pytest.mark.parametrize("lang", ["en", "it"])
def test_parity_with_official_scorer(data_dir, official_items, lang):
    repo = os.environ.get("CRF_OFFICIAL_REPO")
    if not repo:
        pytest.skip("set CRF_OFFICIAL_REPO to a clone of the organisers' repository")
    spec = importlib.util.spec_from_file_location("official_scoring", Path(repo) / "scoring.py")
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)

    notes = load_notes(data_dir, "development", lang)
    rng = random.Random(0)
    preds = []
    for n in notes:  # corrupt the gold so that every kind of error occurs
        g = n.gold()
        rows = [
            ItemPrediction(
                item=i.name,
                value=rng.choice(i.options) if rng.random() < 0.1 else
                ("measured" if "measured" in i.options and g[i.name] != "unknown" else g[i.name]),
                raw_value=g[i.name] if g[i.name] != "unknown" else "1.0",
            )
            for i in official_items
        ]
        preds.append(NotePrediction(document_id=n.document_id, predictions=rows))
    submission = [json.loads(line) for line in submission_lines(preds, official_items, "literal")]
    reference = official.load_jsonl(Path(repo) / "development_data" / "dev_gt.jsonl")
    want = official.Scorer("unknown", lang).calculate_score(reference, submission)
    got = evaluate(notes, preds, official_items, view="literal").macro_f1
    assert 0.3 < got < 1 and got == pytest.approx(want, abs=1e-12)


def test_paired_bootstrap():
    from crf_extraction.evaluation.metrics import paired_bootstrap

    same = paired_bootstrap([0.5, 0.7], [0.5, 0.7])
    assert (same.difference, same.ci_low, same.ci_high, same.better, same.worse) == (0, 0, 0, 0, 0)
    # Constant advantage: no uncertainty. Mixed signs: the interval contains zero.
    shifted = paired_bootstrap([0.6, 0.8, 0.4], [0.5, 0.7, 0.3])
    assert shifted.ci_low == pytest.approx(0.1) and shifted.ci_high == pytest.approx(0.1)
    mixed = paired_bootstrap([1, 0, 1, 0], [0, 1, 0, 1])
    assert mixed.ci_low < 0 < mixed.ci_high and (mixed.better, mixed.worse) == (2, 2)
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [1.0, 0.5])
