import pandas as pd
import pytest

from crf_extraction.data import loader
from crf_extraction.schema import ClinicalNote, CRFItem

ITEMS = [
    CRFItem(name="chest pain", options=("y", "n", "unknown")),
    CRFItem(name="spo2", options=("measured", "unknown")),
]


def note(pairs, doc="1_en"):
    return ClinicalNote(
        document_id=doc,
        clinical_note="t",
        annotations=[{"item": i, "ground_truth": g} for i, g in pairs],
    )


def test_roundtrip_parquet(tmp_path):
    row = {
        "document_id": "7_en",
        "clinical_note": "SpO2 97%",
        "annotations": [{"item": "spo2", "ground_truth": "97%"}],
    }
    pd.DataFrame([row]).to_parquet(loader.split_path(tmp_path, "train", "en"))
    (got,) = loader.load_notes(tmp_path, "train", "en")
    assert got.gold() == {"spo2": "97%"}


def test_missing_file_has_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="crf download"):
        loader.load_items(tmp_path)


def test_validate_accepts_literal_measurements():
    loader.validate_notes([note([("chest pain", "y"), ("spo2", "97%")])], ITEMS)


@pytest.mark.parametrize(
    "notes",
    [
        [note([("spo2", "97%"), ("chest pain", "y")])],  # wrong order
        [note([("chest pain", "maybe"), ("spo2", "unknown")])],  # off-list label
        [note([("chest pain", "y"), ("spo2", "unknown")])] * 2,  # duplicate id
    ],
)
def test_validate_rejects_bad_data(notes):
    with pytest.raises(loader.DatasetError):
        loader.validate_notes(notes, ITEMS)


def test_normalize_label():
    assert loader.normalize_label(ITEMS[1], "97%") == "measured"
    assert loader.normalize_label(ITEMS[1], "unknown") == "unknown"
    assert loader.normalize_label(ITEMS[0], "y") == "y"


@pytest.mark.data
@pytest.mark.parametrize("split, size", [("train", 10), ("development", 80), ("test", 200)])
@pytest.mark.parametrize("lang", ["en", "it"])
def test_official_data_matches_paper(data_dir, official_items, split, size, lang):
    notes = loader.load_notes(data_dir, split, lang)
    assert len(official_items) == 134 and len(notes) == size
    loader.validate_notes(notes, official_items)
