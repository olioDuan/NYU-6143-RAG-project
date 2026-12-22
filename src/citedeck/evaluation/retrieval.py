"""Score the retriever on a labeled question set. See docs/EVALUATION.md."""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from citedeck.config import settings
from citedeck.errors import CiteDeckError
from citedeck.ingestion.index import SlideIndex
from citedeck.ingestion.loader import deck_key

logger = logging.getLogger(__name__)

DEFAULT_KS = [1, 3, 5, 10]


@dataclass
class Scores:
    questions: int
    recall: dict[int, float]  # K -> share of questions with the gold deck in the top K
    mrr: float
    slide_recall: dict[int, float]  # same, for the exact slide; empty without slide labels


def results_path() -> Path:
    return settings.artifacts_dir / "retrieval_results.csv"


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Read a JSON list of questions, each with at least ``question`` and ``gold_deck``."""
    if not path.is_file():
        raise CiteDeckError(f"Question set not found: {path}")
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise CiteDeckError(f"{path} is not valid JSON: {e}") from None
    if not isinstance(items, list) or not items:
        raise CiteDeckError(f"{path} should contain a non-empty JSON list of questions.")
    for n, item in enumerate(items, start=1):
        if not item.get("question") or not item.get("gold_deck"):
            raise CiteDeckError(f"{path}: item {n} needs both `question` and `gold_deck`.")
    return items


def _first(hits: list[bool]) -> int | None:
    """1-based rank of the first hit."""
    return hits.index(True) + 1 if True in hits else None


def evaluate(
    index: SlideIndex, questions: list[dict[str, Any]], ks: list[int]
) -> list[dict[str, Any]]:
    """Return one row per question with the rank of the first correct deck and slide."""
    rows = []
    for n, item in enumerate(questions, start=1):
        gold = deck_key(item["gold_deck"])
        top = index.search(item["question"], max(ks))
        deck_rank = _first([deck_key(s.deck) == gold for s in top])
        row = {
            "id": item.get("id", n),
            "question": item["question"],
            "gold_deck": item["gold_deck"],
            "deck_rank": deck_rank,
            "slide_rank": None,
            "top_slides": "; ".join(s.citation for s in top),
        }
        if gold_slides := item.get("gold_slides"):
            row["slide_rank"] = _first(
                [deck_key(s.deck) == gold and s.page in gold_slides for s in top]
            )
            row["gold_slides"] = gold_slides
        rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]], ks: list[int]) -> Scores:
    def recall_at(rank_key: str, subset: list[dict[str, Any]]) -> dict[int, float]:
        ranks = [r[rank_key] for r in subset]
        return {k: sum(rank is not None and rank <= k for rank in ranks) / len(ranks) for k in ks}

    labeled = [r for r in rows if r.get("gold_slides")]
    return Scores(
        questions=len(rows),
        recall=recall_at("deck_rank", rows),
        mrr=sum(1 / r["deck_rank"] for r in rows if r["deck_rank"]) / len(rows),
        slide_recall=recall_at("slide_rank", labeled) if labeled else {},
    )


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["id", "question", "gold_deck", "deck_rank", "slide_rank", "top_slides"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run(index: SlideIndex, ks: list[int] | None = None) -> tuple[Scores, list[dict[str, Any]]]:
    ks = sorted(set(ks or DEFAULT_KS))
    rows = evaluate(index, load_questions(settings.eval_questions), ks)
    write_csv(rows, results_path())
    return summarize(rows, ks), rows


def main(ks: list[int] | None = None) -> None:
    scores, _ = run(SlideIndex.load(), ks)
    print(f"{scores.questions} questions, MRR {scores.mrr:.3f}\n")
    print("  K   deck" + ("   slide" if scores.slide_recall else ""))
    for k, value in scores.recall.items():
        slide = f"   {scores.slide_recall[k]:.3f}" if scores.slide_recall else ""
        print(f"{k:3d}  {value:.3f}{slide}")
    print(f"\nPer-question results: {results_path()}")
