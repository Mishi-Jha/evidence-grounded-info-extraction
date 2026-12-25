from pathlib import Path

import pytest

from crf_extraction.data.loader import ITEMS_FILE, load_items

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="session")
def data_dir() -> Path:
    if not (DATA_DIR / ITEMS_FILE).exists():
        pytest.skip("shared-task data not downloaded (run `crf download`)")
    return DATA_DIR


@pytest.fixture(scope="session")
def official_items(data_dir):
    return load_items(data_dir)
