# Architecture

```text
src/citedeck/
├── cli.py              citedeck index | serve | eval | viz
├── config.py           settings from CITEDECK_* variables and .env
├── ingestion/
│   ├── loader.py       PDF -> list of Slide
│   ├── embedder.py     sentence-transformers
│   ├── index.py        SlideIndex: FAISS vectors + slides
│   └── build.py        the index command
├── rag/
│   ├── followup.py     rewrite "why?" into a full question
│   ├── guardrail.py    is this question about the slides?
│   ├── prompts.py
│   ├── llm.py          Ollama streaming and output cleanup
│   ├── citations.py    parse citations, match them to slides
│   └── pipeline.py     ties the above together
├── evaluation/         retrieval scores and plots
└── ui/gradio_app.py
```

## Indexing

`load_slides` opens every PDF directly inside the slides folder with PyMuPDF. Each page with
text on it becomes one `Slide(text, deck, page, source)`. Pages are numbered from 1, the same
as in a PDF viewer. Files that are broken or password protected are logged and skipped.

Cleaning removes blank lines, page numbers, one- or two-character symbols and any line that
contains an entry of `CITEDECK_STRIP_HEADER_PATTERNS`. It is deliberately mild: an earlier,
stricter version threw away key terms.

The deck label comes from the file name. `Lecture03_intro.pdf` becomes `Lec 03`, other names
are used as they are. If two files would both be `Lec 03`, both fall back to the file name so
a citation always points to one file.

The index is a folder with two files: `index.faiss` (flat L2) and `slides.json`. The JSON also
records the embedding model, and loading fails with a clear message if it differs from the
configured one.

## Answering

`answer_question` is a generator, so the UI can show the answer while it is being written.

If there is an earlier exchange in the chat, the message is first rewritten into a question that
makes sense on its own, using the last three exchanges. The rewrite is in the language of the
slides, because the default embedding model only knows English, while the answer follows the
language the user typed. The model answering the question never sees its earlier answers, so it
can't use them as a source. Follow-ups get no quiz.

1. **Guardrail.** The question passes if any of its content words occurs in the slides.
   Prefixes and small typos count. So do questions with digits, and Chinese, Japanese or
   Korean text, which can't be split into words this way. Anything else gets a short reply
   listing the indexed decks, without calling the LLM.
2. **Retrieve** the `CITEDECK_TOP_K` nearest slides.
3. **Generate.** Each slide goes into the prompt under a `[Source: Lec 02, Slide 3]` line and
   the model is told to put that label after every sentence. The `<think>` part of reasoning
   models is hidden.
4. **Check citations.** Every `(deck, slide)` pair in the answer is looked up among the
   retrieved slides. Matches are shown next to the chat. The rest, or a complete lack of
   citations, puts a "Check this" note under the answer.
5. **Quiz.** A second call writes one multiple-choice question from the same slides. It is
   skipped when the model said it can't answer.

The context window is set explicitly (`CITEDECK_NUM_CTX`). Ollama cuts longer prompts
without telling you, and its default leaves little room for eight dense slides plus the
model's reasoning.

## Why it is built this way

**One slide per chunk.** Fixed-size chunks would cross slide borders and make citations
vague. The cost is that a very dense slide gets a single, blurry embedding.

**Two LLM calls.** Asking for the answer and the quiz in one prompt made both harder to
control. Two short prompts are easier to change, and the quiz can be turned off.

**No framework.** The project used LangChain at first, but only for a document class and thin
wrappers around FAISS and PyMuPDF. Calling those directly took less code, and the index no
longer has to be unpickled.
