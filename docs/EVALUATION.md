# Evaluating retrieval

`citedeck eval` sends a list of questions through the same search the app uses and checks how
high the right slides rank.

- **Recall@K (deck):** share of questions with a slide from the right deck in the top K.
- **MRR:** mean of 1 / rank of the first slide from the right deck.
- **Recall@K (slide):** same as the first, but only the exact slide counts. Reported when the
  questions have slide labels.

It says nothing about the generated answers.

## Scoring your own slides

Write a JSON list and point `CITEDECK_EVAL_QUESTIONS` at it:

```json
[
  {
    "id": 1,
    "question": "What does detached HEAD mean?",
    "gold_deck": "Git Internals",
    "gold_slides": [4]
  }
]
```

`question` and `gold_deck` are required. `gold_deck` is the label CiteDeck uses in citations
(`Lec 3`, `lec03` and `Lecture 3` are treated as the same). `gold_slides` is optional and
lists every slide you would accept.

Per-question results go to `data/artifacts/<index name>/retrieval_results.csv`.

## Machine-learning decks

15 decks, 835 slides, 15 questions, `all-MiniLM-L6-v2`:

| K | 1 | 3 | 5 | 10 |
| :-- | :--: | :--: | :--: | :--: |
| Recall@K (deck) | 0.933 | 1.000 | 1.000 | 1.000 |

MRR is 0.956. The one question that misses at K = 1 is "How do we compute the Principal
Components (PCA) of a data matrix?", where the right deck comes third.

The questions and per-question ranks are in `data/benchmarks/`. The slides are not
redistributed. With your own copy in `data/corpora/ml-decks/`:

```bash
CITEDECK_ENV_FILE=configs/ml-decks.env citedeck index
CITEDECK_ENV_FILE=configs/ml-decks.env citedeck eval
```
