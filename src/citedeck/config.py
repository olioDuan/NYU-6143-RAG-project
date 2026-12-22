"""Settings, read from ``CITEDECK_*`` environment variables or a ``.env`` file.

Relative paths are resolved against the current directory, so run CiteDeck from
the repository root.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from citedeck.errors import CiteDeckError

ENV_PREFIX = "CITEDECK_"

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _env(name: str, default: str) -> str:
    # `CITEDECK_TOP_K=` in a .env file means "use the default", not "".
    return os.getenv(ENV_PREFIX + name, "").strip() or default


def _env_int(name: str, default: int) -> int:
    raw = _env(name, str(default))
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise CiteDeckError(f"{ENV_PREFIX}{name} must be a positive integer, got {raw!r}.")
    return value


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name, str(default)).lower()
    if raw not in _TRUE | _FALSE:
        raise CiteDeckError(f"{ENV_PREFIX}{name} must be true or false, got {raw!r}.")
    return raw in _TRUE


def _env_list(name: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in _env(name, "").split(",") if item.strip())


def _env_path(name: str, default: str) -> Path:
    return Path(_env(name, default)).expanduser().resolve()


@dataclass(frozen=True)
class Settings:
    app_name: str = "CiteDeck"
    domain_name: str = "the material in these slides"

    slides_dir: Path = Path("data/slides")
    index_dir: Path = Path("data/indexes")
    index_name: str = "default_faiss"
    artifacts_root: Path = Path("data/artifacts")
    eval_questions: Path = Path("data/benchmarks/sample_questions.json")

    llm_model: str = "deepseek-r1:8b"
    embed_model: str = "all-MiniLM-L6-v2"
    num_ctx: int = 8192

    top_k: int = 8
    quiz_enabled: bool = True

    # Lines containing any of these are dropped while cleaning (case-insensitive).
    strip_header_patterns: tuple[str, ...] = ()

    @property
    def index_path(self) -> Path:
        return self.index_dir / self.index_name

    @property
    def artifacts_dir(self) -> Path:
        # One folder per index, so plots from one corpus never show up under another.
        return self.artifacts_root / self.index_name


def load_settings(env_file: str | os.PathLike[str] | None = None) -> Settings:
    """Build settings from the environment.

    ``env_file`` falls back to ``$CITEDECK_ENV_FILE``, then ``.env``. Variables that
    are already set win over the file.
    """
    env_file = env_file or os.getenv(ENV_PREFIX + "ENV_FILE")
    if env_file and not Path(env_file).is_file():
        raise CiteDeckError(f"Env file not found: {env_file}")
    load_dotenv(env_file or ".env", override=False)

    d = Settings
    return Settings(
        app_name=_env("APP_NAME", d.app_name),
        domain_name=_env("DOMAIN_NAME", d.domain_name),
        slides_dir=_env_path("SLIDES_DIR", str(d.slides_dir)),
        index_dir=_env_path("INDEX_DIR", str(d.index_dir)),
        index_name=_env("INDEX_NAME", d.index_name),
        artifacts_root=_env_path("ARTIFACTS_DIR", str(d.artifacts_root)),
        eval_questions=_env_path("EVAL_QUESTIONS", str(d.eval_questions)),
        llm_model=_env("LLM_MODEL", d.llm_model),
        embed_model=_env("EMBED_MODEL", d.embed_model),
        num_ctx=_env_int("NUM_CTX", d.num_ctx),
        top_k=_env_int("TOP_K", d.top_k),
        quiz_enabled=_env_bool("QUIZ_ENABLED", d.quiz_enabled),
        strip_header_patterns=_env_list("STRIP_HEADER_PATTERNS"),
    )


settings = load_settings()
