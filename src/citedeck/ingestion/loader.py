"""Read PDF decks. Every page with text on it becomes one :class:`Slide`."""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from citedeck.config import settings

logger = logging.getLogger(__name__)

# "Lecture03", "Lec 3_intro", "lecture-3", but not "elec2".
_LECTURE_NO = re.compile(r"(?:lecture|(?<![a-z])lec)[\s_-]*(\d+)", re.IGNORECASE)
_PAGE_NO = re.compile(r"(\d+|page\s+\d+(\s+of\s+\d+)?)", re.IGNORECASE)


@dataclass(frozen=True)
class Slide:
    text: str
    deck: str  # label used in citations, e.g. "Lec 03"
    page: int  # 1-based, as shown by any PDF viewer
    source: str  # file name

    @property
    def citation(self) -> str:
        return f"{self.deck}, Slide {self.page}"


def deck_label(pdf_path: Path) -> str:
    """``Lecture03_intro.pdf`` -> ``Lec 03``; other decks go by their file name."""
    m = _LECTURE_NO.search(pdf_path.stem)
    return f"Lec {m.group(1)}" if m else _file_label(pdf_path)


def _file_label(pdf_path: Path) -> str:
    # Brackets and commas would clash with the "(deck, Slide n)" citation format.
    return " ".join(re.sub(r"[()\[\],;]", " ", pdf_path.stem).split())


def deck_key(label: str) -> str:
    """Comparison key, so that ``Lec 3``, ``lec03`` and ``Lecture 3`` are the same deck."""
    m = _LECTURE_NO.fullmatch(label.strip())
    return f"lec-{int(m.group(1))}" if m else label.strip().lower()


def label_decks(pdf_paths: list[Path]) -> dict[Path, str]:
    """Label every deck. If two files would share a label, both keep their file name."""
    labels = {path: deck_label(path) for path in pdf_paths}
    counts = Counter(deck_key(label) for label in labels.values())
    for path, label in labels.items():
        if counts[deck_key(label)] > 1:
            logger.warning("%s is not the only %s, citing it by file name", path.name, label)
            labels[path] = _file_label(path)
    return labels


def clean_page_text(text: str, strip_header_patterns: Iterable[str] | None = None) -> str:
    """Drop blank lines, page numbers, configured headers and stray symbols.

    This is conservative on purpose. Single letters stay because they are often
    variable names.
    """
    if strip_header_patterns is None:
        strip_header_patterns = settings.strip_header_patterns
    patterns = [p.lower() for p in strip_header_patterns if p]

    kept = []
    for line in map(str.strip, text.splitlines()):
        if not line or _PAGE_NO.fullmatch(line):
            continue
        if len(line) <= 2 and not line.isalpha():
            continue
        if any(p in line.lower() for p in patterns):
            continue
        kept.append(line)
    return "\n".join(kept)


def load_slides(slides_dir: Path | None = None) -> list[Slide]:
    """Load all PDFs directly inside ``slides_dir``. Unreadable files are skipped."""
    slides_dir = Path(slides_dir or settings.slides_dir)
    if not slides_dir.is_dir():
        return []
    pdfs = sorted(p for p in slides_dir.iterdir() if p.suffix.lower() == ".pdf")

    slides: list[Slide] = []
    for path, label in label_decks(pdfs).items():
        try:
            with pymupdf.open(path) as doc:
                if doc.needs_pass:
                    logger.error("Skipping %s: password protected", path.name)
                    continue
                pages = [page.get_text() for page in doc]
        except pymupdf.FileDataError as e:
            logger.error("Skipping %s: %s", path.name, e)
            continue

        for number, raw in enumerate(pages, start=1):
            if text := clean_page_text(raw):
                slides.append(Slide(text=text, deck=label, page=number, source=path.name))
    return slides


def render_slide(slide: Slide, dpi: int = 110) -> bytes | None:
    """Render the slide to PNG, or return None if the PDF is gone or got shorter."""
    path = settings.slides_dir / slide.source
    if not path.is_file():
        return None
    with pymupdf.open(path) as doc:
        if slide.page > doc.page_count:
            return None
        return doc[slide.page - 1].get_pixmap(dpi=dpi).tobytes("png")
