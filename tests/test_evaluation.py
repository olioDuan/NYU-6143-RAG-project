import json
from pathlib import Path

import pytest

from citedeck.evaluation.retrieval_eval import load_eval_questions, normalize_lecture_label
from citedeck.ui.gradio_app import _compute_recall

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Lec 3", "lec-3"),
        ("lec03", "lec-3"),
        ("Lecture3", "lec-3"),
        ("Lec 03", "lec-3"),
        ("Intro", "intro"),
        ("   ", None),
        (None, None),
    ],
)
def test_normalize_lecture_label(label, expected):
    assert normalize_lecture_label(label) == expected


def test_compute_recall():
    headers = ["id", "hit@1", "hit@3", "note"]
    rows = [["1", "1", "1", "x"], ["2", "0", "1", "y"], ["3", "0", "0", "z"], ["4", "1", "1", ""]]
    assert _compute_recall(headers, rows) == {1: 0.5, 3: 0.75}


@pytest.mark.parametrize(
    "path",
    [
        "data/benchmarks/sample_eval_questions.json",
        "data/benchmarks/ml_course_eval_questions.json",
    ],
)
def test_benchmark_files_are_well_formed(path):
    items = load_eval_questions(REPO_ROOT / path)
    assert items
    ids = [it["id"] for it in items]
    assert len(ids) == len(set(ids))
    for it in items:
        assert it["question"].strip()
        assert normalize_lecture_label(it["gold_lecture"]).startswith("lec-")


def test_published_results_match_question_set():
    import csv

    questions = json.loads(
        (REPO_ROOT / "data/benchmarks/ml_course_eval_questions.json").read_text("utf-8")
    )
    with open(REPO_ROOT / "data/benchmarks/ml_course_eval_results.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(questions)
    headers = list(rows[0].keys())
    recalls = _compute_recall(headers, [list(r.values()) for r in rows])
    assert recalls[1] == pytest.approx(14 / 15)
    assert recalls[3] == recalls[5] == recalls[10] == 1.0
