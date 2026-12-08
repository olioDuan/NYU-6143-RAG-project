"""Build, save and load the FAISS vector index."""

from __future__ import annotations

from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from citedeck.config import settings
from citedeck.ingestion.embedder import get_embedding_model


def build_index(docs: list[Document]) -> FAISS:
    """Build a FAISS index from a list of Documents."""
    embeddings = get_embedding_model()
    return FAISS.from_documents(docs, embeddings)


def save_index(
    vectorstore: FAISS,
    index_dir: Path | None = None,
    index_name: str | None = None,
) -> None:
    """Persist the FAISS index to ``index_dir / index_name``."""
    if index_dir is None:
        index_dir = settings.index_dir
    if index_name is None:
        index_name = settings.index_name

    index_path = Path(index_dir) / index_name
    index_path.parent.mkdir(parents=True, exist_ok=True)

    vectorstore.save_local(str(index_path))


def load_index(
    index_dir: Path | None = None,
    index_name: str | None = None,
) -> FAISS:
    """Load a FAISS index from disk.

    The index is a local file produced by ``citedeck index``; only load
    indexes you built yourself (it is pickle-backed).
    """
    if index_dir is None:
        index_dir = settings.index_dir
    if index_name is None:
        index_name = settings.index_name

    index_path = Path(index_dir) / index_name

    embeddings = get_embedding_model()
    return FAISS.load_local(
        str(index_path),
        embeddings,
        allow_dangerous_deserialization=True,
    )
