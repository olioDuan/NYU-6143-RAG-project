from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def sample_slides_dir() -> Path:
    return REPO_ROOT / "data" / "slides"
