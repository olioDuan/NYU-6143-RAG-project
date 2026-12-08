"""2D PCA maps of slide embeddings (per slide and per deck centroid)."""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: never open a window

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

from citedeck.config import settings  # noqa: E402
from citedeck.ingestion.embedder import get_embedding_model  # noqa: E402
from citedeck.ingestion.loader import load_all_slides  # noqa: E402

logger = logging.getLogger(__name__)


def slides_plot_path() -> Path:
    return settings.artifacts_dir / "pca_slides.png"


def centers_plot_path() -> Path:
    return settings.artifacts_dir / "pca_deck_centers.png"


def compute_embeddings() -> tuple[np.ndarray, list[str], list[int]]:
    """Embed every slide. Returns ``(embeddings[N, D], lecture_ids, pages)``."""
    logger.info("Loading slides from: %s", settings.slides_dir)
    docs = load_all_slides(settings.slides_dir)
    logger.info("Loaded %d slide-level documents.", len(docs))

    texts = [doc.page_content for doc in docs]
    lectures = [doc.metadata.get("lecture", "Unknown") for doc in docs]
    pages = [doc.metadata.get("page", -1) for doc in docs]

    embed_model = get_embedding_model()
    logger.info("Computing embeddings...")
    embeddings = np.array(embed_model.embed_documents(texts), dtype=np.float32)

    logger.info("Embeddings shape: %s", embeddings.shape)
    return embeddings, lectures, pages


def run_pca(embeddings: np.ndarray, n_components: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Project embeddings to ``n_components`` dimensions."""
    pca = PCA(n_components=n_components, random_state=42)
    reduced = pca.fit_transform(embeddings)
    explained = pca.explained_variance_ratio_
    logger.info("PCA explained variance ratio: %s", explained)
    return reduced, explained


def _deck_sort_key(label: str) -> int:
    last = label.split()[-1]
    return int(last) if last.isdigit() else 999


def plot_pca(reduced: np.ndarray, lectures: list[str]) -> Path:
    """Scatter plot of all slides, colored by deck."""
    out_path = slides_plot_path()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    unique_lecs = sorted(set(lectures), key=_deck_sort_key)
    lecture_to_idx = {lec: i for i, lec in enumerate(unique_lecs)}
    color_ids = np.array([lecture_to_idx[lec] for lec in lectures], dtype=int)
    num_lecs = len(unique_lecs)

    plt.figure(figsize=(10, 8))
    cmap = plt.get_cmap("jet", num_lecs)

    plt.scatter(
        reduced[:, 0],
        reduced[:, 1],
        c=color_ids,
        cmap=cmap,
        alpha=0.7,
        s=30,
        vmin=0,
        vmax=num_lecs - 1,
    )

    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", markersize=8, color=cmap(i), label=lec)
        for i, lec in enumerate(unique_lecs)
    ]
    plt.legend(
        handles=handles, title="Deck", bbox_to_anchor=(1.05, 1), loc="upper left", borderaxespad=0.0
    )

    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.title("PCA of Slide Embeddings")
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    logger.info("Saved slide PCA plot to: %s", out_path)
    return out_path


def plot_lecture_centers(reduced: np.ndarray, lectures: list[str]) -> Path:
    """Plot one point per deck: the mean of its slides in PCA space."""
    out_path = centers_plot_path()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    clusters: dict[str, list[np.ndarray]] = defaultdict(list)
    for coord, lec in zip(reduced, lectures):
        clusters[lec].append(coord)

    labels = list(clusters)
    centers = np.vstack([np.vstack(clusters[lec]).mean(axis=0) for lec in labels])

    plt.figure(figsize=(8, 6))
    plt.scatter(centers[:, 0], centers[:, 1])
    for (x, y), lec in zip(centers, labels):
        plt.text(x, y, lec, fontsize=8, ha="center", va="center")

    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.title("PCA of Deck Centers")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

    logger.info("Saved deck-center PCA plot to: %s", out_path)
    return out_path


def main() -> int:
    embeddings, lectures, _pages = compute_embeddings()
    reduced, _explained = run_pca(embeddings, n_components=2)
    plot_pca(reduced, lectures)
    plot_lecture_centers(reduced, lectures)
    return 0
