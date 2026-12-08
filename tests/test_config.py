from pathlib import Path

from citedeck.config import Settings, load_settings


def test_defaults(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env here
    s = load_settings()
    assert s.app_name == "CiteDeck"
    assert s.top_k == 8
    assert s.llm_model == "deepseek-r1:8b"
    assert s.embed_model == "all-MiniLM-L6-v2"
    assert s.quiz_enabled is True
    assert s.strip_header_patterns == ()
    assert s.index_path == tmp_path / "data" / "indexes" / "default_faiss"


def test_env_overrides(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CITEDECK_TOP_K", "3")
    monkeypatch.setenv("CITEDECK_QUIZ_ENABLED", "false")
    monkeypatch.setenv("CITEDECK_STRIP_HEADER_PATTERNS", " ACME CORP , Confidential ,")
    monkeypatch.setenv("CITEDECK_INDEX_NAME", "my_index")
    s = load_settings()
    assert s.top_k == 3
    assert s.quiz_enabled is False
    assert s.strip_header_patterns == ("ACME CORP", "Confidential")
    assert s.index_path.name == "my_index"


def test_env_file(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CITEDECK_DOMAIN_NAME", raising=False)
    env = tmp_path / "custom.env"
    env.write_text('CITEDECK_DOMAIN_NAME="Intro to Databases"\n')
    s = load_settings(env_file=env)
    assert s.domain_name == "Intro to Databases"
    monkeypatch.delenv("CITEDECK_DOMAIN_NAME", raising=False)


def test_settings_is_frozen():
    s = Settings()
    try:
        s.top_k = 1  # type: ignore[misc]
    except AttributeError:
        return
    raise AssertionError("Settings should be immutable")


def test_relative_paths_resolve_against_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CITEDECK_SLIDES_DIR", "decks")
    assert load_settings().slides_dir == Path(tmp_path / "decks")
