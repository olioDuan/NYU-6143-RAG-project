<div align="center">

# CiteDeck

**Ask your slide decks questions. Get answers that name the slide.**

**English** | [简体中文](README_CN.md)

[![CI](https://github.com/olioDuan/CiteDeck/actions/workflows/ci.yml/badge.svg)](https://github.com/olioDuan/CiteDeck/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

<img src="docs/assets/chat.png" width="860" alt="An answer in the chat, with the slide it cites shown next to it">

</div>

CiteDeck indexes a folder of PDF slides and answers questions about them with a local LLM.
Every sentence is supposed to end with a citation like `(Lec 02, Slide 3)`. CiteDeck checks
those citations against the slides it gave the model, shows you the cited slides, and warns
you when the model cites one it never saw.

It then asks you one multiple-choice question about the same material. The answer stays
folded until you click it.

You can ask follow-ups like *"why?"* or *"when should I avoid it?"*. CiteDeck works out the
full question, shows you how it read it, and searches the slides again.

Everything runs on your machine: [Ollama](https://ollama.com) for the LLM, `all-MiniLM-L6-v2`
for the embeddings, FAISS for search. After the models are downloaded, your slides and
questions don't leave it.

## Quickstart

You need Python 3.10+ and [Ollama](https://ollama.com/download).

```bash
ollama pull deepseek-r1:8b          # about 5 GB

git clone https://github.com/olioDuan/CiteDeck.git
cd CiteDeck
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .

citedeck index    # indexes the sample decks in data/slides/
citedeck serve    # http://127.0.0.1:7860
```

Try *"What is the gradient descent update rule?"* or *"What does detached HEAD mean?"*.

To use your own slides, put the PDFs in `data/slides/` (or point `CITEDECK_SLIDES_DIR` at
another folder) and run `citedeck index` again. Files named like `Lecture03.pdf` or
`Lec3_intro.pdf` are cited as `Lec 03` and `Lec 3`. Anything else is cited by its file name.
Only text is read, so scanned decks need OCR first.

## Commands

| Command | |
| :-- | :-- |
| `citedeck index` | Read every PDF in the slides folder and build the index |
| `citedeck serve [--host H] [--port P] [--share]` | Start the web UI |
| `citedeck eval [-k 1 3 5 10]` | Score retrieval on a labeled question set |
| `citedeck viz` | Plot a 2D map of the slide embeddings |

`make help` lists shortcuts for these and for the development tasks.

## Configuration

Set environment variables, or copy `.env.example` to `.env` and edit it.

| Variable | Default | |
| :-- | :-- | :-- |
| `CITEDECK_SLIDES_DIR` | `data/slides` | Folder with the PDFs |
| `CITEDECK_INDEX_NAME` | `default_faiss` | Use a different name per collection to keep several indexes |
| `CITEDECK_DOMAIN_NAME` | `the material in these slides` | Tells the model what the slides are about |
| `CITEDECK_LLM_MODEL` | `deepseek-r1:8b` | Any chat model in your Ollama |
| `CITEDECK_NUM_CTX` | `8192` | Context window requested from Ollama. Lower it if you run out of memory |
| `CITEDECK_EMBED_MODEL` | `all-MiniLM-L6-v2` | Any sentence-transformers model. Re-index after changing it |
| `CITEDECK_TOP_K` | `8` | Slides given to the model per question |
| `CITEDECK_QUIZ_ENABLED` | `true` | Turn the quiz off to halve the number of LLM calls |
| `CITEDECK_STRIP_HEADER_PATTERNS` | | Comma-separated header or footer text to ignore |
| `CITEDECK_EVAL_QUESTIONS` | `data/benchmarks/sample_questions.json` | Question set for `citedeck eval` |

`CITEDECK_ENV_FILE=path/to/file.env` loads a whole profile. If Ollama runs on another
machine, set its own `OLLAMA_HOST` variable.

The default embedding model is English-only. For slides in other languages, or questions in
a different language than the slides, use a multilingual one such as
`paraphrase-multilingual-MiniLM-L12-v2`.

## How it works

```mermaid
flowchart LR
    A["PDFs"] --> B["One chunk<br/>per slide"] --> D[("FAISS<br/>index")]
    Q["Question"] --> G{"On topic?"}
    G -- no --> X["Say so,<br/>skip the LLM"]
    G -- yes --> R["Top 8 slides"]
    D -.-> R
    R --> L["LLM via Ollama"] --> C["Check citations"] --> U["Answer, cited<br/>slides, quiz"]
```

A slide is already a self-contained unit, so CiteDeck never splits or merges them. That is
what makes an exact citation possible. The citation check confirms that the slide was among
those the model saw. Whether it really backs up the sentence is for you to judge, which is why
the slide is right there. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) goes through each step.

## Retrieval benchmark

Measured on 15 machine-learning decks (835 slides) with one question per topic. The score is
the share of questions where a slide from the right deck shows up in the top K:

| K | 1 | 3 | 5 | 10 |
| :-- | :--: | :--: | :--: | :--: |
| Recall@K | 0.933 (14/15) | 1.000 | 1.000 | 1.000 |

The mean reciprocal rank is 0.956. [docs/EVALUATION.md](docs/EVALUATION.md) has the method
and explains how to score your own slides.

This is what the embeddings of those decks look like, projected to two dimensions:

<img src="docs/assets/embedding_map.png" width="860" alt="PCA of 835 slide embeddings, and the average of each deck">

## Roadmap

- [ ] Hybrid search (BM25 + embeddings) and reranking
- [ ] More backends: OpenAI-compatible APIs, vLLM
- [ ] A larger question set with slide-level labels

## Development

```bash
pip install -e ".[dev]"
make lint test     # needs neither Ollama nor the embedding model
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[Apache-2.0](LICENSE) © [Wenbo (Alfred) Duan](https://github.com/olioDuan).
