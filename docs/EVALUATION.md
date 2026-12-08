# Retrieval evaluation

## What is measured

`citedeck eval` runs every question in a labeled set through the same retriever the app
uses and asks: **does any of the top-K retrieved slides come from the gold lecture?**

- Labels are normalized to `lec-N` (`Lec 03`, `lec3` and `Lecture3` all become `lec-3`).
- Recall@K = (questions with a hit in the top K) / (questions with a gold label).
- Default K values: 1, 3, 5, 10 (`citedeck eval -k 1 3 5 10`).

This is **lecture-level** recall. It does not check that the exact slide was retrieved or
that the generated answer is correct. Treat it as a regression check for the retriever, not
as a measure of answer quality.

## Question-set format

A JSON list; `id`, `question` and `gold_lecture` are required, the rest is free-form.

```json
[
  {
    "id": 1,
    "question": "What parameters are estimated in a Simple Linear Regression model?",
    "gold_lecture": "Lec 02",
    "type": "concept",
    "note": "Keywords: intercept, slope, beta0, beta1"
  }
]
```

## Output

`data/artifacts/retrieval_eval_results.csv`, one row per question:

| column | meaning |
| :-- | :-- |
| `gold_lecture`, `gold_lecture_norm` | label as written and normalized |
| `top_lectures_raw`, `top_lectures_norm` | lectures of the top-max(K) retrieved slides, in rank order |
| `hit@K` | 1 if the gold lecture is in the top K |

## Bundled question sets

| File | Corpus | Size |
| :-- | :-- | :-- |
| `data/benchmarks/sample_eval_questions.json` | the two sample decks in `data/slides/` | 6 |
| `data/benchmarks/ml_course_eval_questions.json` | 15-lecture ML course (not redistributed) | 15 |

## Case study results (ML course)

Configuration: `all-MiniLM-L6-v2`, FAISS flat L2 index, one chunk per slide, 835 slides
across 15 lectures, header `SCHOOL OF ENGINEERING` stripped.

| K | 1 | 3 | 5 | 10 |
| :-- | :--: | :--: | :--: | :--: |
| Recall@K | 0.933 | 1.000 | 1.000 | 1.000 |

The only top-1 miss is "How do we compute the Principal Components (PCA) of a data
matrix?" (gold: Lec 11), which is still found within the top 3. Full per-question results
are in [`data/benchmarks/ml_course_eval_results.csv`](../data/benchmarks/ml_course_eval_results.csv).

**Caveats.** n = 15, roughly one question per lecture (Lec 02–14), written by the project
author, so the numbers have wide uncertainty and are likely optimistic. A more convincing evaluation needs more
questions per lecture, slide-level gold labels and answer-level metrics; these are on the
roadmap.

## Reproducing

```bash
# 1. put your copies of the lecture PDFs in data/corpora/ml-course/
# 2. build the index and evaluate with the case-study profile
CITEDECK_ENV_FILE=configs/ml-course.env citedeck index
CITEDECK_ENV_FILE=configs/ml-course.env citedeck eval
```

Text extraction can differ slightly between PyMuPDF versions (for example, whitespace
around math glyphs), so rebuilt indexes may not be byte-identical to the original.
