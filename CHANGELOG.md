# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-08

Restructuring release. Retrieval, chunking, prompts and the answer/quiz flow are unchanged
(verified against the previous code on the original corpus); everything around them is new.

### Added
- Installable `citedeck` package (`src/` layout, `pyproject.toml`) with a CLI:
  `citedeck index | serve | eval | viz`.
- Configuration through `CITEDECK_*` environment variables / `.env`, plus a
  `configs/ml-course.env` profile for the original case study.
- Two small original sample decks and a matching question set, so a fresh clone runs end to end.
- ML-course retrieval benchmark (`data/benchmarks/`) with a reproducible profile.
- Test suite (config, cleaning, guardrail, pipeline flow with a mocked LLM, evaluation,
  CLI) and GitHub Actions CI (ruff + pytest on Python 3.10 and 3.12).
- `Makefile`, `.env.example`, `docs/ARCHITECTURE.md`, `docs/EVALUATION.md`, `README_CN.md`.

### Changed
- Renamed the project from *Domain-Specific RAG Chat Course Helper* to **CiteDeck**.
- Course-specific strings (course name, institution header) moved from code into config.
- `print` debugging replaced by `logging`; `--log-level DEBUG` shows retrieved slides.
- The Gradio app works with Gradio 5 and 6, and exits with a clear message when no index exists.
- Dependencies declared with version ranges; unused `langchain`, `pandas` and `tqdm` dropped,
  `python-dotenv` added.
- Default paths: `data/slides`, `data/indexes/default_faiss`, `data/artifacts`.

### Removed
- Course PDFs, page excerpts and the prebuilt index from version control (~65 MB).
- Duplicate images; the unused `is_outline_page` helper.

### Fixed
- Typo in the ML benchmark (`sleep` → `slope`).
- README path errors (`slides/` vs `Slides/`, index location, broken section link).

## [0.1.0] - 2025-12-13

Initial prototype.
