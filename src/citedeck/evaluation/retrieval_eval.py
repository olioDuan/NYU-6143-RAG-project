"""Lecture-level retrieval evaluation (Recall@K) against a labeled question set."""

from __future__ import annotations

import csv
import json
import logging
import re
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import FAISS

from citedeck.config import settings
from citedeck.ingestion.indexer import load_index

logger = logging.getLogger(__name__)

DEFAULT_KS = [1, 3, 5, 10]


def result_csv_path() -> Path:
    return settings.artifacts_dir / "retrieval_eval_results.csv"


def normalize_lecture_label(label: str | None) -> str | None:
    """Normalize lecture labels to ``lec-{number}`` for comparison.

    ``'Lec 3'`` / ``'lec03'`` / ``'Lecture3'`` -> ``'lec-3'``; empty -> ``None``;
    labels without digits are lower-cased unchanged.
    """
    if label is None:
        return None

    text = label.strip()
    if not text:
        return None

    m = re.search(r"(\d+)", text)
    if not m:
        return text.lower()

    return f"lec-{int(m.group(1))}"


def load_eval_questions(path: Path) -> list[dict[str, Any]]:
    """Load a JSON list of ``{id, question, gold_lecture, type, note}`` items."""
    if not path.exists():
        raise FileNotFoundError(f"Eval file not found: {path}")

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Eval file must contain a JSON list of questions.")

    logger.info("Loaded %d evaluation questions from %s", len(data), path)
    return data


def evaluate_retrieval(
    vectorstore: FAISS,
    eval_data: list[dict[str, Any]],
    ks: list[int],
    out_csv: Path | None = None,
) -> dict[int, float]:
    """Compute lecture-level Recall@K and write per-question results to CSV."""
    if out_csv is None:
        out_csv = result_csv_path()

    max_k = max(ks)
    retriever = vectorstore.as_retriever(search_kwargs={"k": max_k})

    total = 0
    hits_at_k = {k: 0 for k in ks}
    detailed_rows: list[dict[str, Any]] = []

    for item in eval_data:
        qid = item.get("id")
        question = item.get("question", "")
        gold_lecture_raw = item.get("gold_lecture")

        gold_norm = normalize_lecture_label(gold_lecture_raw)
        if gold_norm is None:
            logger.warning("Skipping question id=%s: missing gold_lecture.", qid)
            continue

        total += 1
        docs = retriever.invoke(question)

        predicted_lectures_raw: list[str] = []
        predicted_lectures_norm: list[str] = []
        for d in docs:
            lec_raw_str = str(d.metadata.get("lecture", "Unknown"))
            predicted_lectures_raw.append(lec_raw_str)
            predicted_lectures_norm.append(normalize_lecture_label(lec_raw_str) or "unknown")

        hits_flags: dict[int, bool] = {}
        for k in ks:
            hit = gold_norm in predicted_lectures_norm[:k]
            hits_flags[k] = hit
            if hit:
                hits_at_k[k] += 1

        row: dict[str, Any] = {
            "id": qid,
            "question": question,
            "gold_lecture": gold_lecture_raw,
            "gold_lecture_norm": gold_norm,
            "top_lectures_raw": "; ".join(predicted_lectures_raw),
            "top_lectures_norm": "; ".join(predicted_lectures_norm),
        }
        for k in ks:
            row[f"hit@{k}"] = int(hits_flags[k])
        detailed_rows.append(row)

    recalls = {k: (hits_at_k[k] / total if total > 0 else 0.0) for k in ks}

    logger.info("Retrieval results over %d questions:", total)
    for k in ks:
        logger.info("  Recall@%-3d %.3f", k, recalls[k])

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "question",
        "gold_lecture",
        "gold_lecture_norm",
        "top_lectures_raw",
        "top_lectures_norm",
    ] + [f"hit@{k}" for k in ks]

    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(detailed_rows)

    logger.info("Detailed results saved to: %s", out_csv)
    return recalls


def main(ks: list[int] | None = None) -> int:
    logger.info("Loading FAISS index from %s", settings.index_path)
    vectorstore = load_index()

    eval_data = load_eval_questions(settings.eval_questions)
    evaluate_retrieval(vectorstore, eval_data, ks or DEFAULT_KS)
    return 0
