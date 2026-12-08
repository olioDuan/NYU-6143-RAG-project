"""PDF slide loading: one cleaned slide (page) becomes one LangChain Document."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document

from citedeck.config import settings


def parse_lecture_id(pdf_path: Path) -> str:
    """Normalize names like ``Lecture1.pdf`` / ``Lec1_Intro.pdf`` to ``Lec X``.

    Falls back to the file stem when no lecture number is found, so arbitrary
    deck names (e.g. ``quarterly_review.pdf``) still get a readable label.
    """
    name = pdf_path.stem

    m = re.search(r"[Ll]ecture\s*(\d+)", name)
    if not m:
        m = re.search(r"[Ll]ec\s*(\d+)", name)

    if m:
        return f"Lec {m.group(1)}"

    return name


def clean_page_text(
    raw_text: str,
    strip_header_patterns: Iterable[str] | None = None,
) -> str:
    """Clean the text of a single slide.

    - drop empty lines
    - drop lines containing a configured header/footer pattern
    - drop bare page numbers / "Page x of y"
    - drop very short, non-alphabetic logo fragments
    """
    if strip_header_patterns is None:
        strip_header_patterns = settings.strip_header_patterns
    patterns = [p.upper() for p in strip_header_patterns if p]

    lines = [line.strip() for line in raw_text.splitlines()]

    cleaned_lines: list[str] = []
    for line in lines:
        if not line:
            continue

        upper = line.upper()

        if any(p in upper for p in patterns):
            continue

        if re.match(r"^(\d+|Page\s+\d+(\s+of\s+\d+)?)$", line, re.IGNORECASE):
            continue

        if len(line) <= 2 and not line.isalpha():
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def load_all_slides(slides_dir: Path | None = None) -> list[Document]:
    """Load every ``*.pdf`` in ``slides_dir``; each page becomes a Document
    with ``source`` / ``lecture`` / ``page`` metadata."""
    if slides_dir is None:
        slides_dir = settings.slides_dir

    docs: list[Document] = []

    pdf_files = sorted(Path(slides_dir).glob("*.pdf"))
    for pdf_path in pdf_files:
        lecture_id = parse_lecture_id(pdf_path)
        loader = PyMuPDFLoader(str(pdf_path))
        pages = loader.load()

        for page_doc in pages:
            cleaned = clean_page_text(page_doc.page_content)
            if not cleaned:
                continue

            meta = dict(page_doc.metadata or {})
            page_num = meta.get("page", meta.get("page_number", 0))

            meta.update(
                {
                    "source": pdf_path.name,
                    "lecture": lecture_id,
                    "page": page_num,
                }
            )

            docs.append(Document(page_content=cleaned, metadata=meta))

    return docs
