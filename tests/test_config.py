from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from citedeck.config import Settings, load_settings
from citedeck.errors import CiteDeckError


@pytest.fixture(autouse=True)
def no_dotenv(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)


def test_defaults(tmp_path):
    s = load_settings()
    assert s.app_name == "CiteDeck"
    assert s.top_k == 8
    assert s.quiz_enabled is True
    assert s.strip_header_patterns == ()
    assert s.index_path == tmp_path / "data" / "indexes" / "default_faiss"


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("CITEDECK_TOP_K", "3")
    monkeypatch.setenv("CITEDECK_QUIZ_ENABLED", "false")
    monkeypatch.setenv("CITEDECK_STRIP_HEADER_PATTERNS", " ACME CORP , Confidential ,")
    monkeypatch.setenv("CITEDECK_INDEX_NAME", "talks")
    s = load_settings()
    assert s.top_k == 3
    assert s.quiz_enabled is False
    assert s.strip_header_patterns == ("ACME CORP", "Confidential")
    assert s.index_path.name == s.artifacts_dir.name == "talks"


def test_blank_values_mean_default(monkeypatch, tmp_path):
    monkeypatch.setenv("CITEDECK_TOP_K", "")
    monkeypatch.setenv("CITEDECK_SLIDES_DIR", " ")
    s = load_settings()
    assert s.top_k == 8
    assert s.slides_dir == tmp_path / "data" / "slides"


@pytest.mark.parametrize(
    ("name", "value"), [("TOP_K", "eight"), ("TOP_K", "0"), ("QUIZ_ENABLED", "flase")]
)
def test_bad_values_are_reported_by_name(monkeypatch, name, value):
    monkeypatch.setenv(f"CITEDECK_{name}", value)
    with pytest.raises(CiteDeckError, match=f"CITEDECK_{name}.*{value}"):
        load_settings()


def test_env_file(monkeypatch, tmp_path):
    # setenv + delenv makes monkeypatch clean up what load_dotenv writes to os.environ
    monkeypatch.setenv("CITEDECK_DOMAIN_NAME", "x")
    monkeypatch.delenv("CITEDECK_DOMAIN_NAME")
    env = tmp_path / "custom.env"
    env.write_text('CITEDECK_DOMAIN_NAME="Intro to Databases"\n')
    assert load_settings(env_file=env).domain_name == "Intro to Databases"


def test_missing_env_file_is_an_error(monkeypatch):
    monkeypatch.setenv("CITEDECK_ENV_FILE", "configs/typo.env")
    with pytest.raises(CiteDeckError, match=r"typo\.env"):
        load_settings()


def test_settings_are_frozen():
    with pytest.raises(FrozenInstanceError):
        Settings().top_k = 1


def test_relative_paths_resolve_against_cwd(monkeypatch, tmp_path):
    monkeypatch.setenv("CITEDECK_SLIDES_DIR", "decks")
    assert load_settings().slides_dir == Path(tmp_path / "decks")
