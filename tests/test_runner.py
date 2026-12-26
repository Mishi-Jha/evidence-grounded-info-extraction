import json
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from crf_extraction import cli
from crf_extraction.config import ExperimentConfig
from crf_extraction.data.loader import ITEMS_FILE, split_path
from crf_extraction.extraction.evidence_grounded import EvidenceGroundedExtractor
from crf_extraction.llm.base import ScriptedBackend
from crf_extraction.postprocess import PostprocessConfig
from crf_extraction.retrieval.embedder import HashingEmbedder
from crf_extraction.retrieval.retriever import EvidenceRetriever, RetrievalConfig
from crf_extraction.runner import RunStore, Scorer
from crf_extraction.schema import ClinicalNote, CRFItem

ITEMS = [
    CRFItem(name="heart rate", options=("bradycardic", "normocardic", "tachycardic", "unknown")),
    CRFItem(name="spo2", options=("measured", "unknown")),
    CRFItem(name="chest pain", options=("y", "n", "unknown")),
]
NOTES = [
    ClinicalNote(
        document_id=f"{i}_en",
        clinical_note=f"HR {hr}, SpO2 9{i}%\n{pain}",
        annotations=[
            {"item": "heart rate", "ground_truth": cat},
            {"item": "spo2", "ground_truth": f"9{i}%"},
            {"item": "chest pain", "ground_truth": "unknown"},
        ],
    )
    for i, (hr, cat, pain) in enumerate(
        [(80, "normocardic", "No dyspnea"), (130, "tachycardic", "Chest pain leaflet given")]
    )
]


def choose(messages, prefix, options):
    if options[0] == "0":
        return {"0": 0.1, "1": 0.9}
    # Always sure about measurements, wrong on heart rate, unsure about pain.
    return {"measured": 1.0} if "measured" in options else (
        {"bradycardic": 1.0} if "bradycardic" in options else {"y": 0.6, "unknown": 0.4})


@pytest.fixture()
def extractor():
    retriever = EvidenceRetriever(ITEMS, HashingEmbedder(), RetrievalConfig(min_dense=2.0))
    return EvidenceGroundedExtractor(retriever, ScriptedBackend(choose=choose))


def test_run_resume_and_partial_line(tmp_path, extractor):
    store = RunStore(tmp_path)
    assert store.run(extractor, NOTES[:1]) == 3
    with store.path.open("a", encoding="utf-8") as f:
        f.write('{"document_id": "1_en", "predic')  # simulated crash
    with pytest.raises(ValueError, match="3 predictions missing"):
        store.predictions(NOTES, ITEMS)
    assert store.run(extractor, NOTES) == 3
    assert store.run(extractor, NOTES) == 0
    assert len(store.predictions(NOTES, ITEMS)) == 2


def test_postprocessing_stages_improve_the_scripted_run(tmp_path, extractor):
    store = RunStore(tmp_path)
    store.run(extractor, NOTES)
    scorer = Scorer(NOTES, store.predictions(NOTES, ITEMS), ITEMS)
    rows = scorer.ablation()
    # The rules alone recover heart rate but not SpO2.
    control = rows["control: vital rules, no LLM"]
    assert rows["control: all unknown"].known_f1 == 0
    assert control.by_kind["categorical"]["f1"] == 1 and control.by_kind["measurement"]["f1"] == 0
    assert rows["raw model output"].macro_f1 < rows["+ validation"].macro_f1
    assert scorer.report(PostprocessConfig(threshold=0.7)).macro_f1 == 1
    assert scorer.tune() == 0.9
    assert rows["+ abstention + validation"].grounded_rate == 1


def test_changed_config_is_refused(tmp_path):
    store = RunStore(tmp_path)
    store.check_config(ExperimentConfig(name="a", approach="all_unknown"))
    store.check_config(ExperimentConfig(name="a", approach="all_unknown"))
    with pytest.raises(ValueError, match="other settings"):
        store.check_config(ExperimentConfig(name="a", approach="baseline"))


def test_config_saved_before_an_option_existed_still_resumes(tmp_path):
    config = ExperimentConfig(name="a", approach="all_unknown")
    old = config.model_dump()
    del old["llm"]["load_in_4bit"]
    (tmp_path / "config.json").write_text(json.dumps(old), encoding="utf-8")
    RunStore(tmp_path).check_config(config)


def test_config_files_are_valid():
    paths = sorted((Path(__file__).parents[1] / "configs").glob("*.yaml"))
    assert paths and all(ExperimentConfig.load(p).name == p.stem for p in paths)
    with pytest.raises(ValidationError):
        ExperimentConfig(name="a", approach="baseline", typo=1)


def test_cli_end_to_end(tmp_path, capsys):
    data = tmp_path / "data"
    data.mkdir()
    pd.DataFrame([{"options": list(i.options), "item": i.name} for i in ITEMS]).to_parquet(data / ITEMS_FILE)
    for split in ("train", "development"):
        pd.DataFrame([n.model_dump() for n in NOTES]).to_parquet(split_path(data, split, "en"))
    config = tmp_path / "floor.yaml"
    config.write_text("name: floor\napproach: all_unknown\n")
    base = ["--data-dir", str(data), "--output-dir", str(tmp_path / "out")]
    for command in ("run", "evaluate", "submit"):
        assert cli.main([*base, command, "--config", str(config)]) == 0
    out = capsys.readouterr().out
    assert "wrote 6 predictions" in out and "raw model output" in out and "submission.zip" in out
