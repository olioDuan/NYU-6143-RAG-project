import re
import zlib
from pathlib import Path

import numpy as np
import pytest

from citedeck.ingestion import index as index_module
from citedeck.ingestion.index import SlideIndex
from citedeck.ingestion.loader import load_slides

REPO_ROOT = Path(__file__).resolve().parents[1]


def bag_of_words(texts):
    """Stand-in for the embedding model, so the tests don't download anything."""
    out = np.zeros((len(texts), 512), dtype=np.float32)
    for row, text in zip(out, texts):
        for word in re.findall(r"[a-z]{3,}", text.lower()):
            row[zlib.crc32(word.encode()) % 512] += 1
        row /= np.linalg.norm(row) or 1
    return out


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch):
    monkeypatch.setattr(index_module, "embed", bag_of_words)


@pytest.fixture
def sample_slides_dir() -> Path:
    return REPO_ROOT / "data" / "slides"


@pytest.fixture
def sample_index(sample_slides_dir) -> SlideIndex:
    return SlideIndex.build(load_slides(sample_slides_dir))
