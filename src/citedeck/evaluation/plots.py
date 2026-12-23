"""Static plots: the embedding map and the Recall@K chart."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox
from sklearn.decomposition import PCA

from citedeck.config import settings
from citedeck.errors import CiteDeckError
from citedeck.evaluation.retrieval import Scores
from citedeck.ingestion.index import SlideIndex

logger = logging.getLogger(__name__)

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"


def map_path() -> Path:
    return settings.artifacts_dir / "embedding_map.png"


def _style(ax: Axes, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)


# Offsets in points and text alignment, in order of preference.
_LABEL_SPOTS = [
    (8, 4, "left"),
    (8, -11, "left"),
    (-8, 4, "right"),
    (-8, -11, "right"),
    (0, 9, "center"),
    (0, -17, "center"),
]


def _label_points(fig: Figure, ax: Axes, points: np.ndarray, labels: list[str]) -> None:
    """Label each point at the first spot that covers no other label or point."""
    fig.draw_without_rendering()  # settles the layout so text sizes can be measured
    r = 4 * fig.dpi / 72
    taken = [
        Bbox.from_bounds(x - r, y - r, 2 * r, 2 * r) for x, y in ax.transData.transform(points)
    ]
    for point, label in zip(points, labels):
        for dx, dy, align in _LABEL_SPOTS:
            text = ax.annotate(
                label if len(label) <= 24 else label[:22] + "...",
                point,
                xytext=(dx, dy),
                textcoords="offset points",
                ha=align,
                fontsize=9,
                color=INK,
            )
            box = text.get_window_extent()
            if not any(box.overlaps(other) for other in taken):
                taken.append(box)
                break
            text.remove()  # if no spot is free the point stays unlabeled


def plot_embedding_map(index: SlideIndex, path: Path | None = None) -> Path:
    """PCA of all slides on the left, deck averages on the right.

    Figures are built without pyplot, whose global state is not safe to use from
    Gradio's worker threads.
    """
    if len(index.slides) < 3:
        raise CiteDeckError("The embedding map needs at least three slides.")

    pca = PCA(n_components=2, random_state=42)
    points = pca.fit_transform(index.embeddings)
    share = pca.explained_variance_ratio_ * 100

    decks = index.decks
    deck_of = np.array([decks.index(s.deck) for s in index.slides])
    # Decks are ordered, so walk a sequential colormap instead of picking random hues.
    colors = mpl.colormaps["viridis"](np.linspace(0, 0.9, len(decks)))

    fig = Figure(figsize=(12, 5.2), layout="constrained")
    left, right = fig.subplots(1, 2)

    left.scatter(*points.T, c=colors[deck_of], s=26, linewidths=0.6, edgecolors="white")
    _style(left, f"Slides ({len(points)})")

    centers = np.array([points[deck_of == i].mean(axis=0) for i in range(len(decks))])
    right.scatter(*centers.T, c=colors, s=70, linewidths=1.2, edgecolors="white")
    right.margins(0.15)
    _style(right, "Deck averages")

    for ax in (left, right):
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_xlabel(f"PC 1 ({share[0]:.0f}% of variance)", color=MUTED, fontsize=9)
        ax.set_ylabel(f"PC 2 ({share[1]:.0f}%)", color=MUTED, fontsize=9)
    _label_points(fig, right, centers, decks)

    path = path or map_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    return path


def plot_recall(scores: Scores) -> Figure:
    series = [("right deck", scores.recall, BLUE)]
    if scores.slide_recall:
        series.append(("exact slide", scores.slide_recall, ORANGE))

    fig = Figure(figsize=(6, 3.2), layout="constrained")
    ax = fig.subplots()
    width = 0.34
    x = np.arange(len(scores.recall))
    for i, (label, recall, color) in enumerate(series):
        offset = (i - (len(series) - 1) / 2) * (width + 0.03)
        bars = ax.bar(x + offset, recall.values(), width, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=3, color=INK, fontsize=9)
    ax.set_xticks(x, [str(k) for k in scores.recall])
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("K", color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    if len(series) > 1:
        fig.legend(loc="outside right upper", frameon=False, fontsize=9, labelcolor=INK)
    _style(ax, "Recall@K")
    return fig


def main() -> None:
    logger.info("Saved %s", plot_embedding_map(SlideIndex.load()))
