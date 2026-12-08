"""Logging setup shared by the CLI entry points."""

from __future__ import annotations

import logging

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def setup_logging(level: str | int = "INFO") -> None:
    """Configure root logging once; quiet down chatty third-party libraries."""
    if isinstance(level, str):
        level = logging.getLevelName(level.upper())
    logging.basicConfig(level=level, format=_FORMAT, datefmt="%H:%M:%S")
    for noisy in ("httpx", "urllib3", "sentence_transformers", "faiss", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
