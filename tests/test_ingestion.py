from pathlib import Path

import pytest

from citedeck.ingestion.loader import clean_page_text, load_all_slides, parse_lecture_id


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("Lecture01.pdf", "Lec 01"),
        ("Lecture 7.pdf", "Lec 7"),
        ("lec3_intro.pdf", "Lec 3"),
        ("Lecture02-Gradient-Descent.pdf", "Lec 02"),
        ("quarterly_review.pdf", "quarterly_review"),
    ],
)
def test_parse_lecture_id(filename, expected):
    assert parse_lecture_id(Path(filename)) == expected


def test_clean_page_text_drops_noise():
    raw = "\n".join(
        [
            "  Gradient Descent  ",
            "",
            "ACME UNIVERSITY SCHOOL OF ENGINEERING",
            "12",
            "Page 3 of 40",
            "•",
            "Update rule: w <- w - eta * grad",
        ]
    )
    out = clean_page_text(raw, strip_header_patterns=["Acme University School of Engineering"])
    assert out == "Gradient Descent\nUpdate rule: w <- w - eta * grad"


def test_clean_page_text_keeps_header_without_pattern():
    out = clean_page_text("ACME UNIVERSITY\nBody", strip_header_patterns=[])
    assert out == "ACME UNIVERSITY\nBody"


def test_clean_page_text_keeps_short_alpha_tokens():
    # Single letters like variable names must survive cleaning.
    assert clean_page_text("x\ny", strip_header_patterns=[]) == "x\ny"


def test_load_sample_decks(sample_slides_dir):
    docs = load_all_slides(sample_slides_dir)
    assert len(docs) == 10
    decks = {d.metadata["lecture"] for d in docs}
    assert decks == {"Lec 01", "Lec 02"}
    first = docs[0]
    assert first.metadata["source"] == "Lecture01-Linear-Regression.pdf"
    assert first.metadata["page"] == 0
    assert all(d.page_content for d in docs)


def test_load_empty_dir(tmp_path):
    assert load_all_slides(tmp_path) == []
