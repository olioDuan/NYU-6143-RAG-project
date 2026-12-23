from __future__ import annotations

import logging
from collections import Counter

from citedeck.config import settings
from citedeck.errors import CiteDeckError
from citedeck.ingestion.index import SlideIndex
from citedeck.ingestion.loader import load_slides

logger = logging.getLogger(__name__)

FEW_SLIDES = 5


def main() -> None:
    logger.info("Reading PDFs from %s", settings.slides_dir)
    slides = load_slides()
    if not slides:
        raise CiteDeckError(
            f"No readable slides in {settings.slides_dir}. Add PDFs with selectable text "
            "(scans need OCR first) or set CITEDECK_SLIDES_DIR."
        )

    for deck, count in Counter(s.deck for s in slides).items():
        note = "  <- fewer than expected, is it a scan?" if count < FEW_SLIDES else ""
        logger.info("  %-24s %4d slides%s", deck, count, note)

    path = SlideIndex.build(slides).save()
    logger.info("Indexed %d slides into %s", len(slides), path)
