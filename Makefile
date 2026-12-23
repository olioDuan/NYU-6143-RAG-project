.DEFAULT_GOAL := help
PY ?= python

.PHONY: help install dev index serve eval viz lint format test samples clean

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

eval: ## Score retrieval on the configured question set
	citedeck eval

viz: ## Plot a 2D map of the slide embeddings
	citedeck viz

lint: ## Lint and check formatting
	ruff check .
	ruff format --check .

format: ## Auto-fix lint issues and format code
	ruff check --fix .
	ruff format .

test: ## Run the test suite (no Ollama or model download needed)
	pytest

samples: ## Redraw the sample decks in data/slides/
	$(PY) scripts/make_sample_decks.py

clean: ## Remove caches and generated plots (keeps your indexes)
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	find data/artifacts -mindepth 1 ! -name .gitkeep -delete
