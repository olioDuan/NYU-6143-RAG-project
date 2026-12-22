"""FAISS index plus the slides behind it, stored as ``index.faiss`` and ``slides.json``."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from functools import cached_property
from pathlib import Path

import faiss
import numpy as np

from citedeck.config import settings
from citedeck.errors import CiteDeckError
from citedeck.ingestion.embedder import embed
from citedeck.ingestion.loader import Slide


class SlideIndex:
    def __init__(self, vectors: faiss.Index, slides: list[Slide]):
        self._vectors = vectors
        self.slides = slides

    @classmethod
    def build(cls, slides: list[Slide]) -> SlideIndex:
        embeddings = embed([s.text for s in slides])
        vectors = faiss.IndexFlatL2(embeddings.shape[1])
        vectors.add(embeddings)
        return cls(vectors, slides)

    def search(self, query: str, k: int) -> list[Slide]:
        """The ``k`` nearest slides, best first."""
        _, ids = self._vectors.search(embed([query]), min(k, len(self.slides)))
        return [self.slides[i] for i in ids[0]]

    @property
    def embeddings(self) -> np.ndarray:
        return self._vectors.reconstruct_n(0, self._vectors.ntotal)

    @property
    def decks(self) -> list[str]:
        """Deck labels in the order they were indexed."""
        return list(dict.fromkeys(s.deck for s in self.slides))

    @cached_property
    def vocabulary(self) -> frozenset[str]:
        words: set[str] = set()
        for s in self.slides:
            words.update(re.findall(r"[^\W\d_]{2,}", f"{s.deck} {s.text}".lower()))
        return frozenset(words)

    def save(self, path: Path | None = None) -> Path:
        path = Path(path or settings.index_path)
        path.mkdir(parents=True, exist_ok=True)
        # faiss.write_index can't open non-ASCII paths on Windows, so write the bytes here.
        (path / "index.faiss").write_bytes(faiss.serialize_index(self._vectors).tobytes())
        meta = {"embed_model": settings.embed_model, "slides": [asdict(s) for s in self.slides]}
        (path / "slides.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path | None = None) -> SlideIndex:
        path = Path(path or settings.index_path)
        if not (path / "slides.json").is_file():
            if (path / "index.pkl").is_file():
                raise CiteDeckError(
                    f"The index at {path} was built by CiteDeck 1.0. Run `citedeck index` again."
                )
            raise CiteDeckError(f"No index at {path}. Run `citedeck index` first.")

        meta = json.loads((path / "slides.json").read_text(encoding="utf-8"))
        if meta["embed_model"] != settings.embed_model:
            raise CiteDeckError(
                f"The index was built with {meta['embed_model']}, but CITEDECK_EMBED_MODEL is "
                f"{settings.embed_model}. Run `citedeck index` again."
            )
        raw = np.frombuffer((path / "index.faiss").read_bytes(), dtype=np.uint8)
        return cls(faiss.deserialize_index(raw), [Slide(**s) for s in meta["slides"]])
