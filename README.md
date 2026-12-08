<div align="center">

# CiteDeck

**Local, citation-grounded Q&A and self-quizzing over PDF slide decks.**

Every answer points back to the exact slide it came from: `(Lec 05, Slide 11)`.

**English** | [简体中文](README_CN.md)

[![CI](https://github.com/olioDuan/CiteDeck/actions/workflows/ci.yml/badge.svg)](https://github.com/olioDuan/CiteDeck/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
![FAISS](https://img.shields.io/badge/vector%20store-FAISS-008080)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20%7C%20DeepSeek--R1-536AF5)
![Gradio](https://img.shields.io/badge/UI-Gradio-FF7C00?logo=gradio&logoColor=white)

<img src="docs/assets/demo_qa_citations.png" width="760" alt="Answer with slide-level citations">

</div>

---

CiteDeck turns a folder of lecture or presentation PDFs into a study assistant that runs
on your own machine. It retrieves the most relevant slides, answers **only** from them with
a citation on every sentence, and follows up with a multiple-choice question so you can
check your understanding.

## Highlights

- **Runs locally.** Embeddings (`all-MiniLM-L6-v2`), the FAISS index and the LLM
  (`deepseek-r1:8b` via [Ollama](https://ollama.com)) all run on your machine. No cloud
  API keys; the only network access is the one-time model download.
- **Slide-level citations.** Each slide is one chunk, so every retrieved passage maps to
  exactly one `(deck, slide)` pair that the model is required to cite.
- **Active-recall self-quiz.** A second LLM pass writes one A–D question, the answer and a
  cited explanation from the same retrieved context.
- **Guardrails before retrieval.** Inputs like `test` or `how to make a pizza` are rejected
  without calling the LLM, and no quiz is produced when the slides don't cover a question.
- **Built-in diagnostics.** Recall@K retrieval evaluation and 2D PCA maps of the embedding
  space, available from the CLI and in the web UI.

## How it works

```mermaid
flowchart LR
    subgraph Indexing["Offline indexing"]
        A["PDF decks<br/>data/slides/"] --> B["Loader & cleaner<br/>one slide = one chunk"]
        B --> C["Embeddings<br/>all-MiniLM-L6-v2"]
        C --> D[("FAISS index<br/>data/indexes/")]
    end

    subgraph Online["Question answering"]
        E["Question<br/>(Gradio UI)"] --> F{"Guardrail"}
        F -- valid --> G["Top-k retriever"]
        D -.-> G
        G --> H["Context tagged<br/>[Source: Lec X, Slide Y]"]
        H --> I["deepseek-r1:8b<br/>via Ollama"]
        I --> J["Cited answer<br/>+ self-quiz"]
        F -- invalid --> K["Polite refusal,<br/>no LLM call"]
    end

    subgraph Diagnostics["Diagnostics"]
        L["Labeled questions<br/>data/benchmarks/"] --> G
        G --> M["Recall@K + CSV"]
        C --> N["PCA maps"]
    end
```

More detail in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quickstart

**Prerequisites:** Python 3.10+ and [Ollama](https://ollama.com/download).

```bash
ollama pull deepseek-r1:8b          # one-time, ~5 GB

git clone https://github.com/olioDuan/CiteDeck.git
cd CiteDeck
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .

citedeck index    # embeds the two bundled sample decks in data/slides/
citedeck serve    # opens the web UI at http://127.0.0.1:7860
```

Try *"What is the gradient descent update rule?"*. To use your own material, drop PDFs into
`data/slides/` (or point `CITEDECK_SLIDES_DIR` elsewhere) and run `citedeck index` again.

> The first `index` run downloads the embedding model from Hugging Face (~90 MB).
> Make sure Ollama is running (`ollama serve` or the desktop app) before `serve`.

## Usage

| Command | What it does |
| :-- | :-- |
| `citedeck index` | Parse every PDF in the slides directory and build the FAISS index |
| `citedeck serve [--host H] [--port P] [--share]` | Launch the Gradio UI (Chat / PCA Maps / Evaluation tabs) |
| `citedeck eval [-k 1 3 5 10]` | Lecture-level Recall@K on a labeled question set → CSV |
| `citedeck viz` | Render PCA maps of slide embeddings → PNG |

Each command has a matching `make` target (`make index`, `make serve`, …); run `make help`.

### Configuration

Settings come from environment variables or a `.env` file (`cp .env.example .env`).

| Variable | Default | Purpose |
| :-- | :-- | :-- |
| `CITEDECK_SLIDES_DIR` | `data/slides` | Folder of PDF decks to index |
| `CITEDECK_INDEX_NAME` | `default_faiss` | Index name under `CITEDECK_INDEX_DIR` (`data/indexes`) |
| `CITEDECK_DOMAIN_NAME` | `the course covered by these slides` | Inserted into the system prompt |
| `CITEDECK_LLM_MODEL` | `deepseek-r1:8b` | Any chat model available in your Ollama |
| `CITEDECK_EMBED_MODEL` | `all-MiniLM-L6-v2` | Any sentence-transformers model |
| `CITEDECK_TOP_K` | `8` | Slides retrieved per question |
| `CITEDECK_QUIZ_ENABLED` | `true` | Append the self-quiz to answers |
| `CITEDECK_STRIP_HEADER_PATTERNS` | *(empty)* | Comma-separated header/footer text to remove from slides |
| `CITEDECK_EVAL_QUESTIONS` | `data/benchmarks/sample_eval_questions.json` | Question set used by `eval` |

Deck files named like `Lecture03.pdf` or `Lec3_intro.pdf` are cited as `Lec 3`; any other
name is cited by its filename. A whole profile can be loaded with
`CITEDECK_ENV_FILE=path/to/file.env`.

## Case study: a 15-lecture machine-learning course

CiteDeck started as a course project on the slides of a 15-lecture graduate ML course
(835 slides after cleaning). Those slides are not redistributed here; the configuration
and evaluation data needed to reproduce the run are in
[`configs/ml-course.env`](configs/ml-course.env) and [`data/benchmarks/`](data/benchmarks/).

**Retrieval.** On 15 hand-labeled exam-style questions, lecture-level Recall@K was:

| K | 1 | 3 | 5 | 10 |
| :-- | :--: | :--: | :--: | :--: |
| Recall@K | 0.933 (14/15) | 1.000 | 1.000 | 1.000 |

This is a small sanity check, not a benchmark: it measures whether *a slide from the right
lecture* is retrieved, not whether the exact slide or the final answer is correct. See
[docs/EVALUATION.md](docs/EVALUATION.md) for the method and how to reproduce it.

**Embedding space.** Slides from the same lecture cluster together, and the lecture
centroids roughly follow the syllabus order:

<p align="center">
  <img src="docs/assets/pca_slides.png" width="49%" alt="PCA of slide embeddings">
  <img src="docs/assets/pca_deck_centers.png" width="45%" alt="PCA of lecture centroids">
</p>

<details>
<summary><b>More screenshots</b> (from the original course deployment)</summary>
<br>

| Self-quiz with cited explanation | Formula question (LaTeX rendering) |
| :--: | :--: |
| <img src="docs/assets/demo_self_quiz.png" width="420"> | <img src="docs/assets/demo_formula.png" width="420"> |
| **Off-topic question** | **Invalid input (`test`)** |
| <img src="docs/assets/demo_guardrail_offtopic.png" width="420"> | <img src="docs/assets/demo_guardrail_invalid.png" width="420"> |
| **PCA Maps tab** | **Evaluation tab** |
| <img src="docs/assets/ui_pca_tab.png" width="420"> | <img src="docs/assets/ui_eval_tab.png" width="420"> |

</details>

## Limitations

These are known and on purpose for v1, which only restructured the project:

- **The guardrail vocabulary is tuned for ML.** Off-topic detection uses a keyword
  heuristic; for other subjects, short questions may be rejected until it is made
  corpus-aware.
- **Text only.** Figures, diagrams and scanned slides are not parsed (no OCR or vision model).
- **Single-turn.** Chat history is not yet passed to the model.
- **Citations depend on the LLM.** The prompt requires them, but they are not verified
  after generation.
- **Slide numbers are 0-based.** Citations use PyMuPDF's page index, so `Slide 11` is the
  12th page of the PDF.

## Roadmap

- [x] v1.0: installable package, CLI, configuration, tests and CI
- [ ] Corpus-aware guardrail (derive the vocabulary from the indexed decks)
- [ ] Hybrid retrieval (BM25 + dense, reciprocal-rank fusion) and cross-encoder reranking
- [ ] Multi-turn chat with query rewriting; streaming responses
- [ ] Slide-level and answer-level evaluation (MRR/nDCG, faithfulness)
- [ ] Pluggable LLM backends (Ollama, OpenAI-compatible, vLLM)
- [ ] Migrate off the deprecated `langchain-community` integrations

## Project layout

```text
src/citedeck/
├── config.py           # Settings from env / .env
├── cli.py              # `citedeck` command
├── ingestion/          # PDF loading & cleaning, embeddings, FAISS index
├── rag/                # guardrail, retrieval, prompts, answer + quiz generation
├── evaluation/         # Recall@K evaluation, PCA visualisation
└── ui/gradio_app.py    # web UI
data/
├── slides/             # your PDFs (two sample decks included)
├── benchmarks/         # labeled questions + published case-study results
├── indexes/            # generated, git-ignored
└── artifacts/          # generated plots and CSVs, git-ignored
```

## Development

```bash
pip install -e ".[dev]"
make lint test     # ruff + pytest; no Ollama or model download needed
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[Apache-2.0](LICENSE). © [Wenbo (Alfred) Duan](https://github.com/olioDuan).
