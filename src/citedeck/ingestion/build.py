"""Offline indexing: load slides, sanity-check them, build and save the index."""

from __future__ import annotations

import logging
from collections import Counter

from citedeck.config import settings
from citedeck.ingestion.indexer import build_index, save_index
from citedeck.ingestion.loader import load_all_slides

logger = logging.getLogger(__name__)

MIN_SLIDES_PER_DECK = 5


def main() -> int:
    logger.info("Loading slides from: %s", settings.slides_dir)
    docs = load_all_slides(settings.slides_dir)

    total_docs = len(docs)
    logger.info("Loaded %d cleaned slide documents.", total_docs)

    if total_docs == 0:
        logger.error(
            "No slides found. Put PDF files in %s (or set CITEDECK_SLIDES_DIR).",
            settings.slides_dir,
        )
        return 1

    counts = Counter(d.metadata.get("lecture", "Unknown") for d in docs)
    logger.info("Slides per deck:")
    for deck_id in sorted(counts):
        count = counts[deck_id]
        if count < MIN_SLIDES_PER_DECK:
            logger.warning("  %-15s: %d slides (suspiciously few)", deck_id, count)
        else:
            logger.info("  %-15s: %d slides", deck_id, count)

    logger.info("Building FAISS index...")
    vectorstore = build_index(docs)

    logger.info("Saving index to: %s", settings.index_path)
    save_index(vectorstore, settings.index_dir, settings.index_name)

    logger.info("Done.")
    return 0
