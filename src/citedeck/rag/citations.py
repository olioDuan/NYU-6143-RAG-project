"""Find the slides an answer cites and check that they were actually retrieved."""

from __future__ import annotations

import re

from citedeck.ingestion.loader import Slide, deck_key

# "Lec 05, Slide 11", "Lec 05, Slides 3-5, 8"
_CITATION = re.compile(
    r"(?:source:\s*)?(?P<deck>[^\s,;()\[\]（）【】][^;()\[\]（）【】\n]*?)\s*[,，]\s*"
    r"slides?\s*(?P<pages>\d+(?:\s*(?:[-–,，&]|and)\s*\d+)*)",
    re.IGNORECASE,
)


def _expand(pages: str) -> list[int]:
    """``"3-5, 8"`` -> ``[3, 4, 5, 8]``"""
    numbers: list[int] = []
    for part in re.split(r"[,，&]|and", pages):
        first, *rest = (int(n) for n in re.findall(r"\d+", part))
        last = rest[0] if rest else first
        # A huge range is a model slip. Keep its two ends and move on.
        numbers += range(first, last + 1) if 0 <= last - first < 50 else [first, last]
    return numbers


def parse_citations(answer: str) -> list[tuple[str, int]]:
    """All ``(deck, page)`` pairs in the order they first appear."""
    found = []
    for m in _CITATION.finditer(answer):
        found += [(m["deck"].strip(" <>*\"'`"), page) for page in _expand(m["pages"])]
    return list(dict.fromkeys(found))


def match_citations(answer: str, retrieved: list[Slide]) -> tuple[list[Slide], list[str]]:
    """Split citations into retrieved slides and ones the model was never shown."""
    by_key = {(deck_key(s.deck), s.page): s for s in retrieved}
    labels = {s.deck for s in retrieved}
    cited: dict[Slide, None] = {}
    unknown: dict[str, None] = {}
    for deck, page in parse_citations(answer):
        # "as shown in Lec 05, Slide 11" parses with the lead-in words attached.
        deck = next(
            (d for d in labels if re.search(rf"[^a-z0-9]{re.escape(d)}$", deck, re.IGNORECASE)),
            deck,
        )
        if slide := by_key.get((deck_key(deck), page)):
            cited[slide] = None
        else:
            unknown[f"{deck}, Slide {page}"] = None
    return list(cited), list(unknown)
