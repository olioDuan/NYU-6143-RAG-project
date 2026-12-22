from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np

from citedeck.config import settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_model(name: str):
    from sentence_transformers import SentenceTransformer

    logger.info("Loading embedding model: %s", name)
    return SentenceTransformer(name)


def embed(texts: list[str]) -> np.ndarray:
    """Return a ``(len(texts), dim)`` float32 array."""
    model = _load_model(settings.embed_model)
    flat = [t.replace("\n", " ") for t in texts]
    return np.asarray(model.encode(flat, show_progress_bar=False), dtype=np.float32)
