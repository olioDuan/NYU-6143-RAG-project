"""Embedding model factory."""

from __future__ import annotations

import logging

from langchain_community.embeddings import HuggingFaceEmbeddings

from citedeck.config import settings

logger = logging.getLogger(__name__)


def get_embedding_model() -> HuggingFaceEmbeddings:
    logger.info("Loading HuggingFace embedding model: %s", settings.embed_model)
    return HuggingFaceEmbeddings(model_name=settings.embed_model)
