# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [1.2.0] - Unreleased

Run `citedeck index` again after updating. The index format changed.

### Fixed
- Slide numbers in citations were one too low. They now match the page number in a PDF viewer.
- The guardrail only knew machine-learning terms. It rejected valid questions about other
  subjects, all questions in Chinese, and even some about the sample decks ("What is early
  stopping?"). It now uses the words in your slides.
- Long prompts could be cut silently by Ollama's default context window. It is now set through
  `CITEDECK_NUM_CTX`.
- `$5 and $10` was rendered as math, and inline formulas always got their own line.
- Reasoning leaked into the answer when a model left out the opening `<think>` tag.
- One broken or password-protected PDF aborted the whole index. It is now skipped.
- `.PDF` files were ignored on case-sensitive systems, and two decks with the same lecture
  number got the same citation label.
- The Evaluation tab could show new numbers next to an old chart, and plots from one index
  could show up under another.
- Deck names with a year in them ("Q1 2024", "Q2 2024") counted as the same deck in `eval`.
- A mistyped `CITEDECK_ENV_FILE` was ignored. Blank or invalid settings, a missing index and
  Ollama not running caused tracebacks. All of these now give a one-line message.
- Gradio's usage analytics are off.

### Added
- Follow-up questions. A message like "why?" is rewritten into a full question, which is shown
  above the answer and used for a new search.
- The chat shows the cited slides next to the answer.
- Citations are checked against the retrieved slides, with a warning when they don't match.
- Answers appear while they are being written.
- The quiz solution is folded until you open it.
- `eval` reports MRR and, for questions with `gold_slides`, slide-level recall.
- A third sample deck, on Git, and a CI job that runs the sample questions with the real
  embedding model.

### Changed
- Answers follow the language of the question.
- LangChain is gone. The index is a FAISS file plus JSON instead of a pickle.
- `viz` writes one `embedding_map.png` and reads the vectors from the index.
- Artifacts go to `data/artifacts/<index name>/`.
- Question sets use `gold_deck` instead of `gold_lecture`.
- Gradio 6 is required.

## [1.0.0] - 2026-12-08

Restructuring release. Retrieval, chunking, prompts and the answer/quiz flow are unchanged
(verified against the previous code on the original corpus); everything around them is new.

### Added
- Installable `citedeck` package (`src/` layout, `pyproject.toml`) with a CLI:
  `citedeck index | serve | eval | viz`.
- Configuration through `CITEDECK_*` environment variables / `.env`.
- Two small original sample decks and a matching question set, so a fresh clone runs end to end.
- Retrieval benchmark (`data/benchmarks/`) with a reproducible profile.
- Test suite (config, cleaning, guardrail, pipeline flow with a mocked LLM, evaluation,
  CLI) and GitHub Actions CI (ruff + pytest on Python 3.10 and 3.12).
- `Makefile`, `.env.example`, `docs/ARCHITECTURE.md`, `docs/EVALUATION.md`, `README_CN.md`.

### Changed
- Renamed the project to **CiteDeck**.
- Domain name and header text moved from code into config.
- `print` debugging replaced by `logging`; `--log-level DEBUG` shows retrieved slides.
- The Gradio app works with Gradio 5 and 6, and exits with a clear message when no index exists.
- Dependencies declared with version ranges; unused `langchain`, `pandas` and `tqdm` dropped,
  `python-dotenv` added.
- Default paths: `data/slides`, `data/indexes/default_faiss`, `data/artifacts`.

### Removed
- Source PDFs, page excerpts and the prebuilt index from version control (~65 MB).
- Duplicate images; the unused `is_outline_page` helper.

### Fixed
- Typo in the ML benchmark (`sleep` → `slope`).
- README path errors (`slides/` vs `Slides/`, index location, broken section link).

## [0.1.0] - 2025-12-13

Initial prototype.
