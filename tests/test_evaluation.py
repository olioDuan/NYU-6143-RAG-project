import csv
import json

import pytest

from citedeck.errors import CiteDeckError
from citedeck.evaluation.plots import plot_embedding_map, plot_recall
from citedeck.evaluation.retrieval import Scores, evaluate, load_questions, summarize, write_csv
from citedeck.ingestion.index import SlideIndex
from conftest import REPO_ROOT

BENCHMARKS = REPO_ROOT / "data" / "benchmarks"


def test_scores_on_the_sample_decks(sample_index, tmp_path):
    questions = load_questions(BENCHMARKS / "sample_questions.json")
    rows = evaluate(sample_index, questions, ks=[1, 5])
    scores = summarize(rows, [1, 5])
    assert scores.questions == len(questions)
    assert scores.recall[1] <= scores.recall[5]
    assert scores.slide_recall[5] <= scores.recall[5]

    write_csv(rows, tmp_path / "out.csv")
    with open(tmp_path / "out.csv", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == len(questions)


def test_summarize():
    rows = [
        {"deck_rank": 1, "slide_rank": 2, "gold_slides": [4]},
        {"deck_rank": 4, "slide_rank": None, "gold_slides": [1]},
        {"deck_rank": None, "slide_rank": None},
    ]
    scores = summarize(rows, [1, 5])
    assert scores.recall == {1: pytest.approx(1 / 3), 5: pytest.approx(2 / 3)}
    assert scores.mrr == pytest.approx((1 + 1 / 4) / 3)
    assert scores.slide_recall == {1: 0, 5: 0.5}


def test_sample_labels_point_at_real_slides(sample_index):
    slides = {(s.deck, s.page) for s in sample_index.slides}
    for q in load_questions(BENCHMARKS / "sample_questions.json"):
        assert {(q["gold_deck"], n) for n in q["gold_slides"]} <= slides


def test_published_results_match_the_readme():
    questions = load_questions(BENCHMARKS / "ml_decks_questions.json")
    with open(BENCHMARKS / "ml_decks_results.csv", encoding="utf-8") as f:
        rows = [{**r, "deck_rank": int(r["deck_rank"])} for r in csv.DictReader(f)]
    assert [r["question"] for r in rows] == [q["question"] for q in questions]
    scores = summarize(rows, [1, 3])
    assert f"{scores.recall[1]:.3f}" in (REPO_ROOT / "README.md").read_text("utf-8")
    assert scores.recall[3] == 1


@pytest.mark.parametrize("content", ["{", "{}", "[]", '[{"question": "no label"}]'])
def test_bad_question_sets_are_reported(tmp_path, content):
    path = tmp_path / "q.json"
    path.write_text(content)
    with pytest.raises(CiteDeckError, match="q.json"):
        load_questions(path)


def test_question_ids_are_unique():
    for path in BENCHMARKS.glob("*_questions.json"):
        ids = [q["id"] for q in json.loads(path.read_text("utf-8"))]
        assert len(ids) == len(set(ids))


def test_plots(sample_index, tmp_path):
    assert plot_embedding_map(sample_index, tmp_path / "map.png").stat().st_size > 0
    for slide_recall in ({}, {1: 0.25, 3: 0.5}):
        scores = Scores(questions=4, recall={1: 0.5, 3: 1.0}, mrr=0.7, slide_recall=slide_recall)
        plot_recall(scores).savefig(tmp_path / "recall.png")


def test_map_needs_a_few_slides(sample_index, tmp_path):
    with pytest.raises(CiteDeckError, match="at least three"):
        plot_embedding_map(SlideIndex.build(sample_index.slides[:2]), tmp_path / "map.png")
