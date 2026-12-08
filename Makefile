.DEFAULT_GOAL := help
PY ?= python

.PHONY: help install dev index serve eval viz lint format test sample clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install: ## Install CiteDeck (runtime only)
	$(PY) -m pip install -e .

dev: ## Install CiteDeck with dev tools (pytest, ruff, reportlab)
	$(PY) -m pip install -e ".[dev]"

index: ## Build the FAISS index from data/slides/
	citedeck index

serve: ## Launch the Gradio UI (needs Ollama running)
	citedeck serve

eval: ## Run Recall@K on the configured benchmark questions
	citedeck eval

viz: ## Render PCA maps of slide embeddings into data/artifacts/
	citedeck viz

lint: ## Lint and check formatting
	ruff check src tests scripts
	ruff format --check src tests scripts

format: ## Auto-fix lint issues and format code
	ruff check --fix src tests scripts
	ruff format src tests scripts

test: ## Run the test suite (no Ollama or model download needed)
	pytest

sample: ## Regenerate the bundled sample decks
	$(PY) scripts/make_sample_deck.py

clean: ## Remove caches and generated artifacts (keeps your indexes)
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	find data/artifacts -type f ! -name .gitkeep -delete
