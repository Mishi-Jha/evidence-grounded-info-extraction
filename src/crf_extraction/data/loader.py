"""Download and load the official shared-task datasets (Hugging Face org ``NLP-FBK``)."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from crf_extraction.schema import MEASURED, UNKNOWN, ClinicalNote, CRFItem, ItemKind

LANGUAGES = ("en", "it")
SPLIT_REPOS = {
    "train": "NLP-FBK/dyspnea-crf-train",
    "development": "NLP-FBK/dyspnea-crf-development",
    "test": "NLP-FBK/dyspnea-crf-test",
}
ITEMS_REPO = "NLP-FBK/dyspnea-valid-options"
ITEMS_FILE = "valid_options.parquet"


class DatasetError(ValueError):
    """The files on disk do not match the documented shared-task format."""


def download(data_dir: str | Path) -> list[Path]:
    """Fetch every split in both languages plus the item list. Skips existing files."""
    from huggingface_hub import hf_hub_download

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    wanted = [(ITEMS_REPO, "data/train-00000-of-00001.parquet", data_dir / ITEMS_FILE)]
    for split, repo in SPLIT_REPOS.items():
        for lang in LANGUAGES:
            wanted.append((repo, f"data/{lang}-00000-of-00001.parquet", split_path(data_dir, split, lang)))
    for repo, filename, target in wanted:
        if not target.exists():
            cached = hf_hub_download(repo, filename, repo_type="dataset")
            target.write_bytes(Path(cached).read_bytes())
    return [target for *_, target in wanted]


def split_path(data_dir: str | Path, split: str, lang: str) -> Path:
    if split not in SPLIT_REPOS or lang not in LANGUAGES:
        raise DatasetError(f"unknown split/language: {split}/{lang}")
    return Path(data_dir) / f"{split}_{lang}.parquet"


def _read(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `crf download` first")
    return pd.read_parquet(path).to_dict("records")


def load_items(data_dir: str | Path) -> list[CRFItem]:
    rows = _read(Path(data_dir) / ITEMS_FILE)
    return [CRFItem(name=r["item"], options=tuple(r["options"])) for r in rows]


def load_notes(data_dir: str | Path, split: str, lang: str) -> list[ClinicalNote]:
    return [
        ClinicalNote(
            document_id=r["document_id"],
            clinical_note=r["clinical_note"],
            annotations=None if r.get("annotations") is None else list(r["annotations"]),
        )
        for r in _read(split_path(data_dir, split, lang))
    ]


def validate_notes(notes: Iterable[ClinicalNote], items: list[CRFItem]) -> None:
    """Check ids, item order and label values. The official scorer aligns by position,

    so an item-order mismatch would silently corrupt scores.
    """
    names = [i.name for i in items]
    by_name = {i.name: i for i in items}
    seen: set[str] = set()
    for note in notes:
        if note.document_id in seen:
            raise DatasetError(f"duplicate document_id {note.document_id}")
        seen.add(note.document_id)
        if note.annotations is None:
            continue
        if [a.item for a in note.annotations] != names:
            raise DatasetError(f"{note.document_id}: items differ from the official list")
        for a in note.annotations:
            item = by_name[a.item]
            if item.kind is not ItemKind.MEASUREMENT and a.ground_truth not in item.options:
                raise DatasetError(f"{note.document_id}: {a.ground_truth!r} invalid for {a.item!r}")


def normalize_label(item: CRFItem, label: str) -> str:
    """Map a released label onto the official option list.

    The paper and option list define lab-type items as ``measured``/``unknown``, but the
    released gold stores the literal text (``"97%"``).
    """
    if item.kind is ItemKind.MEASUREMENT and label != UNKNOWN:
        return MEASURED
    return label
