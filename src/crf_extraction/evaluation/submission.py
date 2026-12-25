"""Official submission file: ``{"document_id", "predictions": [{"item", "prediction"}]}``."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from crf_extraction.evaluation.metrics import LabelView, submitted_value
from crf_extraction.schema import CRFItem, NotePrediction

# File name that the organisers' checker puts at the root of the Codabench archive.
ARCHIVE_NAME = "mock_data_dev_codabench.jsonl"


def submission_lines(
    predictions: list[NotePrediction], items: list[CRFItem], view: LabelView
) -> list[str]:
    lines = []
    for note in predictions:
        by_name = {p.item: p for p in note.predictions}
        rows = [
            {"item": i.name, "prediction": submitted_value(by_name[i.name], view)} for i in items
        ]
        lines.append(
            json.dumps({"document_id": note.document_id, "predictions": rows}, ensure_ascii=False)
        )
    return lines


def write_submission(
    path: str | Path, predictions: list[NotePrediction], items: list[CRFItem], view: LabelView
) -> Path:
    """Write the JSONL and, next to it, a ZIP ready for Codabench."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(submission_lines(predictions, items, view)) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    with zipfile.ZipFile(path.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(ARCHIVE_NAME, text)
    return path
