from dataclasses import replace

from citedeck.errors import CiteDeckError
from citedeck.ingestion import loader
from citedeck.rag.pipeline import Reply
from citedeck.ui import gradio_app


def test_app_builds(sample_index):
    assert gradio_app.build_app(sample_index).title == "CiteDeck"
    assert gradio_app.FAVICON.is_file()


def test_respond_streams_text_and_cited_slides(monkeypatch, sample_index, sample_slides_dir):
    monkeypatch.setattr(loader, "settings", replace(loader.settings, slides_dir=sample_slides_dir))
    slide = sample_index.slides[0]

    def fake_answer(_question, _index, _history):
        yield Reply("Hel")
        yield Reply("Hello", [slide], [slide])

    monkeypatch.setattr(gradio_app, "answer_question", fake_answer)
    first, last = gradio_app.make_respond(sample_index)("question", [])
    assert first == ("Hel", [])
    text, [(image, caption)] = last
    assert (text, caption) == ("Hello", slide.citation)
    assert image.width > image.height


def test_respond_shows_errors_in_the_chat(monkeypatch, sample_index):
    def broken(_question, _index, _history):
        raise CiteDeckError("Can't reach Ollama.")
        yield

    monkeypatch.setattr(gradio_app, "answer_question", broken)
    assert list(gradio_app.make_respond(sample_index)("q", [])) == [("Can't reach Ollama.", [])]


def test_history_becomes_pairs():
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "Why?"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Because."}]},
    ]
    assert gradio_app._pairs(messages) == [("Why?", "Because.")]
