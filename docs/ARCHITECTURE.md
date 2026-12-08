# Architecture

CiteDeck has three pipelines that share one loader, one embedding model and one index.

## 1. Offline indexing: `citedeck index`

| Step | Module | Notes |
| :-- | :-- | :-- |
| Load PDFs | `ingestion/loader.py` | `PyMuPDFLoader`; every `*.pdf` directly inside `CITEDECK_SLIDES_DIR` |
| Clean text | `clean_page_text` | Drops blank lines, bare page numbers / `Page x of y`, ≤2-char non-alphabetic fragments, and lines containing any `CITEDECK_STRIP_HEADER_PATTERNS` entry. Deliberately conservative, because earlier aggressive cleaning removed key terms. |
| Chunk | — | **One slide = one chunk.** No fixed-size splitting, so each chunk has exactly one `(deck, page)` identity. Empty slides are skipped. |
| Metadata | `load_all_slides` | `source` (file name), `lecture` (`Lec N` parsed from the file name, else the file stem), `page` (0-based page index) |
| Embed | `ingestion/embedder.py` | `HuggingFaceEmbeddings(all-MiniLM-L6-v2)`, 384-dim |
| Index | `ingestion/indexer.py` | `FAISS.from_documents`, saved to `CITEDECK_INDEX_DIR/CITEDECK_INDEX_NAME` |

`build.py` also logs a per-deck slide count and warns about decks with fewer than five
slides, which usually means a parsing problem.

## 2. Question answering: `citedeck serve`

`rag/pipeline.py::rag_answer` runs this sequence for each chat message:

1. **Guardrail** (`is_valid_question`). A cheap lexical heuristic that runs before any
   retrieval or LLM call. It accepts if the text contains a domain keyword; if it has a
   question word but no domain keyword, it needs at least five tokens of three or more
   letters; it also accepts text with digits or at least three such tokens. Anything else
   gets a fixed refusal with no LLM call. The keyword list is tuned for the ML case-study
   corpus (see *Limitations* in the README).
2. **Retrieve.** Top-`k` (`CITEDECK_TOP_K`, default 8) by FAISS similarity.
3. **Format context.** Each chunk is prefixed with `[Source: Lec X, Slide Y]`.
4. **Answer.** `ollama.chat` with the system prompt in `rag/prompts.py`: answer only from
   context, say "cannot answer" otherwise, cite every sentence, use `$$…$$` LaTeX.
   `<think>…</think>` blocks from DeepSeek-R1 are removed, and single `$` is promoted to
   `$$` so Gradio renders the math.
5. **Self-quiz.** If quizzes are enabled, something was retrieved and the answer does not
   contain "cannot answer", a second `ollama.chat` call produces one A–D question with the
   correct answer and a cited explanation. Otherwise a "Self-Quiz: Not available" note is
   appended.

The Gradio app (`ui/gradio_app.py`) wraps this in a `ChatInterface` and adds two
diagnostic tabs. It loads the index once at startup and refuses to start, with a clear
message, if the index is missing.

## 3. Diagnostics

- `evaluation/retrieval_eval.py`: lecture-level Recall@K over a labeled JSON question set.
  Writes a per-question CSV to `CITEDECK_ARTIFACTS_DIR`. See [EVALUATION.md](EVALUATION.md).
- `evaluation/visualize.py`: re-embeds all slides, fits a 2-component PCA
  (`random_state=42`) and saves a per-slide scatter plot and a per-deck centroid plot.

The UI's PCA and Evaluation tabs show cached artifacts when they exist and recompute only
when you press *Refresh*.

## Configuration

`config.py` builds an immutable `Settings` object at import time from `CITEDECK_*`
environment variables, after loading `.env` (or the file named by `CITEDECK_ENV_FILE`).
Relative paths are resolved against the current working directory.

## Design choices worth knowing

- **Slide-sized chunks** trade recall on very dense slides for exact, unambiguous citations.
  On lecture decks this works well because a slide is already a self-contained unit.
- **The guardrail runs before retrieval** so that junk input never costs an LLM call and
  never produces a misleading quiz.
- **Two LLM calls instead of one** keep the answer prompt and the quiz prompt simple and
  independently controllable (`CITEDECK_QUIZ_ENABLED`).
