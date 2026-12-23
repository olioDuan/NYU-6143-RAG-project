from dataclasses import replace
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from citedeck.errors import CiteDeckError
from citedeck.ingestion import index as index_module
from citedeck.ingestion import loader
from citedeck.ingestion.index import SlideIndex
from citedeck.ingestion.loader import (
    clean_page_text,
    deck_key,
    deck_label,
    label_decks,
    load_slides,
    render_slide,
)


def write_pdf(path, pages, **save_options):
    with pymupdf.open() as doc:
        for text in pages:
            doc.new_page().insert_text((72, 72), text)
        doc.save(path, **save_options)


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("Lecture01.pdf", "Lec 01"),
        ("Lecture 7.pdf", "Lec 7"),
        ("lec3_intro.pdf", "Lec 3"),
        ("LECTURE_12.pdf", "Lec 12"),
        ("ml-lec-4.pdf", "Lec 4"),
        ("elec2.pdf", "elec2"),
        ("quarterly_review.pdf", "quarterly_review"),
        ("Roadmap, final (v2).pdf", "Roadmap final v2"),
    ],
)
def test_deck_label(filename, expected):
    assert deck_label(Path(filename)) == expected


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Lec 3", "lec-3"),
        ("lec03", "lec-3"),
        ("Lecture 3", "lec-3"),
        ("Intro", "intro"),
        ("2024 Q1", "2024 q1"),
        ("Lecture1-lab", "lecture1-lab"),
    ],
)
def test_deck_key(label, expected):
    assert deck_key(label) == expected


def test_decks_with_the_same_number_keep_their_file_names():
    paths = [Path("Lecture1-intro.pdf"), Path("Lec01_lab.pdf"), Path("Lecture2.pdf")]
    assert list(label_decks(paths).values()) == ["Lecture1-intro", "Lec01_lab", "Lec 2"]


def test_clean_page_text_drops_noise():
    raw = "\n".join(
        [
            "  Gradient Descent  ",
            "",
            "ACME UNIVERSITY",
            "12",
            "Page 3 of 40",
            "•",
            "Update rule: w <- w - eta * grad",
        ]
    )
    cleaned = clean_page_text(raw, strip_header_patterns=["Acme University"])
    assert cleaned == "Gradient Descent\nUpdate rule: w <- w - eta * grad"
    assert "ACME UNIVERSITY" in clean_page_text(raw, strip_header_patterns=[])


def test_clean_page_text_keeps_variable_names():
    assert clean_page_text("x\ny", strip_header_patterns=[]) == "x\ny"


def test_load_sample_decks(sample_slides_dir):
    slides = load_slides(sample_slides_dir)
    assert len(slides) == 16
    assert {s.deck for s in slides} == {"Lec 01", "Lec 02", "Git Internals"}


def test_page_numbers_match_the_pdf_viewer(sample_slides_dir):
    rule = next(s for s in load_slides(sample_slides_dir) if s.text.startswith("Update rule"))
    assert rule.citation == "Lec 02, Slide 3"
    with pymupdf.open(sample_slides_dir / rule.source) as doc:
        assert "Update rule" in doc.load_page(2).get_text()


def test_unreadable_pdfs_are_skipped(tmp_path, caplog):
    write_pdf(tmp_path / "good.PDF", ["Hello slides"])
    write_pdf(
        tmp_path / "locked.pdf",
        ["Secret"],
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="pw",
        owner_pw="pw",
    )
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf")
    (tmp_path / "empty.pdf").touch()
    assert [s.source for s in load_slides(tmp_path)] == ["good.PDF"]
    for name in ("locked.pdf", "broken.pdf", "empty.pdf"):
        assert f"Skipping {name}" in caplog.text


def test_load_from_missing_folder(tmp_path):
    assert load_slides(tmp_path / "nowhere") == []


def test_render_slide(monkeypatch, sample_slides_dir):
    monkeypatch.setattr(loader, "settings", replace(loader.settings, slides_dir=sample_slides_dir))
    slide = load_slides(sample_slides_dir)[0]
    assert render_slide(slide).startswith(b"\x89PNG")
    assert render_slide(replace(slide, page=99)) is None
    assert render_slide(replace(slide, source="gone.pdf")) is None


def test_index_round_trip(sample_index, tmp_path):
    path = sample_index.save(tmp_path / "索引")
    loaded = SlideIndex.load(path)
    assert loaded.slides == sample_index.slides
    assert np.array_equal(loaded.embeddings, sample_index.embeddings)
    assert loaded.search("learning rate step size", 1)[0].citation == "Lec 02, Slide 3"
    assert len(loaded.search("anything", k=500)) == len(loaded.slides)


def test_index_from_another_model_is_refused(sample_index, tmp_path, monkeypatch):
    path = sample_index.save(tmp_path / "idx")
    other = replace(index_module.settings, embed_model="some-other-model")
    monkeypatch.setattr(index_module, "settings", other)
    with pytest.raises(CiteDeckError, match="some-other-model"):
        SlideIndex.load(path)


def test_index_from_v1_asks_for_a_rebuild(tmp_path):
    (tmp_path / "index.pkl").touch()
    with pytest.raises(CiteDeckError, match="built by CiteDeck 1.0"):
        SlideIndex.load(tmp_path)
