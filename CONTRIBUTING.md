# Contributing

Thanks for your interest in CiteDeck! Bug reports, ideas and pull requests are welcome.

## Development setup

```bash
git clone https://github.com/olioDuan/CiteDeck.git
cd CiteDeck
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

The test suite needs neither Ollama nor the embedding model:

```bash
make lint     # ruff check + ruff format --check
make test     # pytest
make format   # auto-fix and format
```

To try the app end to end you also need [Ollama](https://ollama.com) with
`ollama pull deepseek-r1:8b`, then `make index serve`.

## Pull requests

- Keep each PR focused on one change, and add or update tests when behavior changes.
- `make lint test` should pass; CI runs the same checks.
- If a change affects retrieval or prompts, mention how it moves the
  `citedeck eval` numbers on the sample set (or your own).
- Commit messages: short imperative summary (`Add BM25 retriever`, `Fix page offset in citations`).

## Reporting bugs

Please open an issue with your OS, Python version, `citedeck --version`, the command you ran
and the full error output (`--log-level DEBUG` helps).
