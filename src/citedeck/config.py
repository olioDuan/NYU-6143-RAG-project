"""Runtime configuration.

Every setting has a sensible default and can be overridden with an environment
variable (or a ``.env`` file in the working directory). Relative paths are
resolved against the current working directory, so run CiteDeck from the
repository root (``make`` targets do this for you).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ENV_PREFIX = "CITEDECK_"


def _env(name: str, default: str) -> str:
    return os.getenv(ENV_PREFIX + name, default)


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _env_list(name: str) -> tuple[str, ...]:
    raw = _env(name, "")
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _env_path(name: str, default: str) -> Path:
    return Path(_env(name, default)).expanduser().resolve()


@dataclass(frozen=True)
class Settings:
    """Immutable settings snapshot. Build one with :func:`load_settings`."""

    # Branding / prompt wording
    app_name: str = "CiteDeck"
    domain_name: str = "the course covered by these slides"

    # Data locations
    slides_dir: Path = Path("data/slides")
    index_dir: Path = Path("data/indexes")
    index_name: str = "default_faiss"
    artifacts_dir: Path = Path("data/artifacts")
    eval_questions: Path = Path("data/benchmarks/sample_eval_questions.json")

    # Models
    llm_model: str = "deepseek-r1:8b"
    embed_model: str = "all-MiniLM-L6-v2"

    # Retrieval / generation
    top_k: int = 8
    max_history: int = 3  # reserved: chat history is not yet injected into prompts
    quiz_enabled: bool = True

    # Ingestion: lines containing any of these (case-insensitive) are dropped
    strip_header_patterns: tuple[str, ...] = field(default_factory=tuple)

    @property
    def index_path(self) -> Path:
        return self.index_dir / self.index_name


def load_settings(env_file: str | os.PathLike[str] | None = None) -> Settings:
    """Read settings from the environment, after loading ``env_file`` if present.

    ``env_file`` defaults to ``$CITEDECK_ENV_FILE`` or ``.env``. Variables already
    set in the process environment take precedence over the file.
    """
    if env_file is None:
        env_file = os.getenv(ENV_PREFIX + "ENV_FILE", ".env")
    if Path(env_file).exists():
        load_dotenv(env_file, override=False)

    return Settings(
        app_name=_env("APP_NAME", Settings.app_name),
        domain_name=_env("DOMAIN_NAME", Settings.domain_name),
        slides_dir=_env_path("SLIDES_DIR", "data/slides"),
        index_dir=_env_path("INDEX_DIR", "data/indexes"),
        index_name=_env("INDEX_NAME", Settings.index_name),
        artifacts_dir=_env_path("ARTIFACTS_DIR", "data/artifacts"),
        eval_questions=_env_path("EVAL_QUESTIONS", "data/benchmarks/sample_eval_questions.json"),
        llm_model=_env("LLM_MODEL", Settings.llm_model),
        embed_model=_env("EMBED_MODEL", Settings.embed_model),
        top_k=_env_int("TOP_K", Settings.top_k),
        max_history=_env_int("MAX_HISTORY", Settings.max_history),
        quiz_enabled=_env_bool("QUIZ_ENABLED", Settings.quiz_enabled),
        strip_header_patterns=_env_list("STRIP_HEADER_PATTERNS"),
    )


settings = load_settings()
