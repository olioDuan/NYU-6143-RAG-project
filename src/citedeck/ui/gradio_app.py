"""Web UI: chat with the cited slides next to it, plus two diagnostic tabs."""

from __future__ import annotations

import io
import logging
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import gradio as gr
from PIL import Image

from citedeck.config import settings
from citedeck.errors import CiteDeckError
from citedeck.evaluation import plots, retrieval
from citedeck.ingestion.index import SlideIndex
from citedeck.ingestion.loader import Slide, render_slide
from citedeck.rag.pipeline import answer_question

logger = logging.getLogger(__name__)

FAVICON = Path(__file__).parent / "assets" / "favicon.png"

CSS = """
.app-title { margin-bottom: 0 }
.app-title p { color: var(--body-text-color-subdued) }
.cited .thumbnail-item { aspect-ratio: 16 / 9 }
"""

LATEX_DELIMITERS = [
    {"left": "$$", "right": "$$", "display": True},
    {"left": "\\[", "right": "\\]", "display": True},
    {"left": "\\(", "right": "\\)", "display": False},
]

TABLE_HEADERS = ["#", "Question", "Gold deck", "Deck rank", "Slide rank"]


@lru_cache(maxsize=64)
def _slide_image(slide: Slide) -> Image.Image | None:
    png = render_slide(slide)
    return Image.open(io.BytesIO(png)) if png else None


def _gallery(slides: list[Slide]) -> list[tuple[Image.Image, str]]:
    images = [(_slide_image(s), s.citation) for s in slides]
    return [(image, caption) for image, caption in images if image]


def _pairs(messages: list[dict]) -> list[tuple[str, str]]:
    """Gradio's flat message list as (question, reply) pairs."""
    texts = ["".join(part.get("text", "") for part in m["content"]) for m in messages]
    return list(zip(texts[::2], texts[1::2]))


def make_respond(index: SlideIndex):
    def respond(message: str, history: list[dict]) -> Iterator[tuple[str, list]]:
        if not message.strip():
            yield "Type a question first.", []
            return
        try:
            for reply in answer_question(message, index, _pairs(history)):
                yield reply.text, _gallery(reply.cited)
        except CiteDeckError as e:
            yield str(e), []
            return

        logger.info(
            "%r: %d slides retrieved, %d cited", message, len(reply.retrieved), len(reply.cited)
        )
        for slide in reply.retrieved:
            logger.debug("  %s (%s)", slide.citation, slide.source)

    return respond


def _chat_tab(index: SlideIndex) -> None:
    with gr.Row(equal_height=False):
        cited = gr.Gallery(
            label="Cited slides",
            columns=1,
            height=620,
            object_fit="contain",
            elem_classes="cited",
            render=False,
        )
        with gr.Column(scale=3):
            gr.ChatInterface(
                fn=make_respond(index),
                chatbot=gr.Chatbot(
                    show_label=False,
                    height=560,
                    latex_delimiters=LATEX_DELIMITERS,
                    buttons=["copy"],
                    placeholder="Ask about anything on the slides.",
                ),
                additional_outputs=[cited],
                analytics_enabled=False,
            )
        with gr.Column(scale=2):
            cited.render()


def _map_tab(index: SlideIndex) -> None:
    gr.Markdown("Slide embeddings projected to two dimensions. Similar slides sit close together.")
    button = gr.Button("Draw the map")
    image = gr.Image(show_label=False, type="filepath", buttons=["download", "fullscreen"])

    def draw() -> str:
        try:
            return str(plots.plot_embedding_map(index))
        except CiteDeckError as e:
            raise gr.Error(str(e)) from None

    button.click(draw, outputs=image)


def _eval_tab(index: SlideIndex) -> None:
    gr.Markdown(f"Runs the questions in `{settings.eval_questions.name}` through the retriever.")
    button = gr.Button("Run the evaluation")
    summary = gr.Markdown()
    chart = gr.Plot(show_label=False)
    table = gr.Dataframe(headers=TABLE_HEADERS, interactive=False, wrap=True)

    def run():
        try:
            scores, rows = retrieval.run(index)
        except CiteDeckError as e:
            raise gr.Error(str(e)) from None
        keys = ["id", "question", "gold_deck", "deck_rank", "slide_rank"]
        cells = [["-" if r[k] is None else r[k] for k in keys] for r in rows]
        text = f"**{scores.questions}** questions, MRR **{scores.mrr:.3f}**"
        return text, plots.plot_recall(scores), cells

    button.click(run, outputs=[summary, chart, table])


def build_app(index: SlideIndex) -> gr.Blocks:
    # Gradio phones home by default, which would break the "runs locally" promise.
    with gr.Blocks(title=settings.app_name, analytics_enabled=False, fill_width=True) as demo:
        gr.Markdown(
            f"# {settings.app_name}\n{len(index.slides)} slides from {len(index.decks)} decks",
            elem_classes="app-title",
        )
        with gr.Tab("Chat"):
            _chat_tab(index)
        with gr.Tab("Embedding map"):
            _map_tab(index)
        with gr.Tab("Evaluation"):
            _eval_tab(index)
    return demo


def main(host: str = "127.0.0.1", port: int | None = None, share: bool = False) -> None:
    demo = build_app(SlideIndex.load())
    demo.launch(
        server_name=host,
        server_port=port,
        share=share,
        favicon_path=FAVICON,
        theme=gr.themes.Soft(font=["ui-sans-serif", "system-ui", "sans-serif"]),
        css=CSS,
        footer_links=[],
    )
