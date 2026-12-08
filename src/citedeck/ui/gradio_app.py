"""Gradio web UI with three tabs: Chat, PCA Maps and Evaluation."""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import gradio as gr
from langchain_community.vectorstores import FAISS

from citedeck.config import settings
from citedeck.evaluation import retrieval_eval, visualize
from citedeck.ingestion.indexer import load_index
from citedeck.rag.pipeline import rag_answer

logger = logging.getLogger(__name__)

FAVICON = Path("docs/assets/favicon.png")

# Gradio 6 moved `theme` / `css` from the Blocks constructor to `launch()`.
_GRADIO_MAJOR = int(gr.__version__.split(".")[0])

CUSTOM_CSS = """
button.selected, button.tab_button {
    font-size: 20px !important;
    font-weight: bold !important;
    padding: 10px 20px !important;
}
button.selected {
    color: #2563eb !important;
    border-color: #2563eb !important;
}
"""

CHAT_DESCRIPTION = (
    "Local retrieval-augmented QA over your PDF slide decks.\n\n"
    "How to use:\n"
    "- Ask concrete questions about the slide content, for example:\n"
    '  (1) "What is backpropagation and where is it used?"\n'
    '  (2) "How is PCA applied in this course?"\n'
    '  (3) "Explain the difference between training error and test error."\n'
    '- Avoid vague inputs like "test" or off-topic questions such as "how to make a pizza".\n\n'
    "For each valid question, the system retrieves the most relevant slides, generates an "
    "answer with slide-level citations (e.g., (Lec 05, Slide 11)), and produces a short "
    "self-quiz to help you check your understanding."
)


# --------------------------------------------------------------------------- chat


def make_respond(vectorstore: FAISS):
    """Build the ChatInterface callback bound to a loaded vector store."""

    def respond(message: str, history) -> str:
        if not message or not message.strip():
            return "Please enter a question about the indexed slides."

        answer, docs = rag_answer(message, vectorstore, chat_history=[])

        logger.info("Question: %s | retrieved %d slides", message, len(docs))
        if not docs:
            logger.debug("No documents retrieved (guardrail rejected or empty index).")
        for i, doc in enumerate(docs, start=1):
            source = doc.metadata.get("source", "unknown")
            slide = doc.metadata.get("page", "unknown")
            preview = doc.page_content[:100].replace("\n", " ")
            logger.debug("  #%d [%s | Slide %s] %s...", i, source, slide, preview)
        logger.debug("Answer: %s", answer)

        return answer

    return respond


# ---------------------------------------------------------------------- PCA tab


def load_pca(force: bool = False):
    """Show existing PCA plots; recompute when missing or ``force=True``."""
    img1, img2 = visualize.slides_plot_path(), visualize.centers_plot_path()

    if force or not img1.exists() or not img2.exists():
        visualize.main()

    status_text = "\n".join(
        [
            f"PCA slide-level: {'OK' if img1.exists() else 'MISSING'} ({img1.name})",
            f"PCA deck-centers: {'OK' if img2.exists() else 'MISSING'} ({img2.name})",
        ]
    )
    return (
        status_text,
        str(img1) if img1.exists() else None,
        str(img2) if img2.exists() else None,
    )


# ----------------------------------------------------------------- evaluation tab


def _read_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    with open(path, encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows:
        return [], []
    return rows[0], rows[1:]


def _compute_recall(headers: list[str], rows: list[list[str]]) -> dict[int, float]:
    """Recall@K from the ``hit@K`` columns of an evaluation CSV."""
    hit_cols: dict[int, int] = {}
    for i, h in enumerate(headers):
        if h.startswith("hit@"):
            try:
                hit_cols[int(h.split("@", 1)[1])] = i
            except ValueError:
                pass

    recalls: dict[int, float] = {}
    n = len(rows)
    for k in sorted(hit_cols):
        col = hit_cols[k]
        if n == 0:
            recalls[k] = 0.0
            continue
        s = 0
        for r in rows:
            try:
                s += int(r[col])
            except (ValueError, IndexError):
                pass
        recalls[k] = s / n
    return recalls


def _plot_recall(recalls: dict[int, float], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = sorted(recalls)
    plt.figure(figsize=(5.5, 3.5))
    plt.bar([str(k) for k in ks], [recalls[k] for k in ks])
    plt.ylim(0, 1.0)
    plt.xlabel("K")
    plt.ylabel("Recall@K")
    plt.title("Retrieval Recall@K")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def load_eval(force: bool = False):
    """Show existing evaluation results; re-run retrieval eval when missing or
    ``force=True``. The Recall@K plot is derived from the CSV only."""
    eval_csv = retrieval_eval.result_csv_path()
    eval_plot = settings.artifacts_dir / "recall_at_k.png"
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)

    if force or not eval_csv.exists():
        retrieval_eval.main()

    if not eval_csv.exists():
        return "Evaluation CSV missing.", [], None

    headers, rows = _read_csv(eval_csv)
    recalls = _compute_recall(headers, rows)

    if force or not eval_plot.exists():
        _plot_recall(recalls, eval_plot)

    summary_lines = [f"Total questions: {len(rows)}"]
    summary_lines += [f"Recall@{k}: {recalls[k]:.3f}" for k in sorted(recalls)]

    table = [headers] + rows
    return "\n".join(summary_lines), table, str(eval_plot) if eval_plot.exists() else None


# --------------------------------------------------------------------- layout


def build_pca_tab() -> gr.Blocks:
    with gr.Blocks() as demo:
        gr.Markdown("## PCA Visualization")
        status = gr.Markdown("Loading PCA artifacts...")
        img1 = gr.Image(label="Slide-level PCA", type="filepath")
        img2 = gr.Image(label="Deck centers PCA", type="filepath")

        refresh_btn = gr.Button("Refresh PCA (recompute)")
        refresh_btn.click(fn=lambda: load_pca(force=True), outputs=[status, img1, img2])
        demo.load(fn=lambda: load_pca(force=False), outputs=[status, img1, img2])
    return demo


def build_eval_tab() -> gr.Blocks:
    with gr.Blocks() as demo:
        gr.Markdown("## Retrieval Evaluation")
        summary = gr.Markdown("Loading evaluation artifacts...")
        plot = gr.Image(label="Recall@K", type="filepath")
        table = gr.Dataframe(label="Detailed Results (CSV)", interactive=False, wrap=True)

        refresh_btn = gr.Button("Refresh Evaluation (re-run)")
        refresh_btn.click(fn=lambda: load_eval(force=True), outputs=[summary, table, plot])
        demo.load(fn=lambda: load_eval(force=False), outputs=[summary, table, plot])
    return demo


def build_app(vectorstore: FAISS) -> tuple[gr.Blocks, dict]:
    """Assemble the UI. Returns the Blocks and the kwargs to pass to ``launch``."""
    title = f"{settings.app_name}: Slide QA & Self-Quiz"

    chat_ui = gr.ChatInterface(
        fn=make_respond(vectorstore),
        title=title,
        description=CHAT_DESCRIPTION,
    )
    pca_ui = build_pca_tab()
    eval_ui = build_eval_tab()

    theme = gr.themes.Soft(font=["ui-sans-serif", "system-ui", "sans-serif"])
    style = {"theme": theme, "css": CUSTOM_CSS}
    blocks_kwargs = style if _GRADIO_MAJOR < 6 else {}
    launch_kwargs = style if _GRADIO_MAJOR >= 6 else {}

    with gr.Blocks(title=settings.app_name, **blocks_kwargs) as demo:
        gr.Markdown(f"# {settings.app_name}", elem_classes=["center-text"])
        with gr.Tabs():
            with gr.Tab("💬 Chat"):
                chat_ui.render()
            with gr.Tab("🗺️ PCA Maps"):
                pca_ui.render()
            with gr.Tab("📊 Evaluation"):
                eval_ui.render()

    return demo, launch_kwargs


def main(host: str = "127.0.0.1", port: int | None = None, share: bool = False) -> int:
    if not settings.index_path.exists():
        logger.error(
            "No index found at %s. Build one first with `citedeck index` (or `make index`).",
            settings.index_path,
        )
        return 1

    vectorstore = load_index()
    demo, launch_kwargs = build_app(vectorstore)
    demo.launch(
        server_name=host,
        server_port=port,
        share=share,
        favicon_path=str(FAVICON) if FAVICON.exists() else None,
        **launch_kwargs,
    )
    return 0
