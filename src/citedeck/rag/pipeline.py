"""Core RAG pipeline: query guardrail -> retrieval -> cited answer -> self-quiz."""

from __future__ import annotations

import re

import ollama
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from citedeck.config import settings
from citedeck.rag import prompts

ChatHistory = list[tuple[str, str]]  # (user, assistant)

_THINK_BLOCK = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


def get_retriever(vectorstore: FAISS):
    """Build a top-k retriever from the vector store."""
    return vectorstore.as_retriever(search_kwargs={"k": settings.top_k})


def format_context_with_sources(docs: list[Document]) -> str:
    """Format retrieved documents into blocks headed by ``[Source: Lec X, Slide Y]``."""
    blocks: list[str] = []
    for doc in docs:
        lecture = doc.metadata.get("lecture", "Unknown")
        page = doc.metadata.get("page", "?")
        header = f"[Source: {lecture}, Slide {page}]"
        blocks.append(f"{header}\n{doc.page_content.strip()}")
    return "\n\n".join(blocks)


def promote_single_dollar_to_double(text: str) -> str:
    """Turn ``$x$`` into ``$$x$$`` so Gradio's Markdown renders it as math."""
    return re.sub(r"(?<!\$)\$(?!\$)", "$$", text)


def call_llm(question: str, context: str, chat_history: ChatHistory) -> str:
    """Generate an answer grounded strictly in ``context``, with slide citations."""
    # Kept for future multi-turn support; history is not injected into the prompt yet.
    _recent_history = chat_history[-settings.max_history :]

    response = ollama.chat(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": prompts.answer_system_prompt(settings.domain_name)},
            {"role": "user", "content": prompts.answer_user_prompt(question, context)},
        ],
    )

    content = response["message"]["content"]
    # Strip DeepSeek-R1 style <think> blocks.
    final_answer = _THINK_BLOCK.sub("", content).strip()
    return promote_single_dollar_to_double(final_answer)


def generate_self_quiz(question: str, context: str) -> str:
    """Generate one multiple-choice question (with answer and cited explanation)
    from the same retrieved context."""
    if not context.strip():
        return (
            "Self-Quiz:\nQ: Not available (no context retrieved).\nCorrect Answer: N/A\n"
            "Explanation: The system could not retrieve relevant slides."
        )

    response = ollama.chat(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": prompts.quiz_system_prompt(settings.domain_name)},
            {"role": "user", "content": prompts.quiz_user_prompt(question, context)},
        ],
    )

    content = response["message"]["content"]
    quiz_text = _THINK_BLOCK.sub("", content).strip()

    # Ensure a 'Self-Quiz' header so the UI can detect the section.
    if "Self-Quiz" not in quiz_text:
        quiz_text = "Self-Quiz:\n" + quiz_text
    return quiz_text


# Vocabulary used by the query guardrail. Note: tuned for the ML case-study
# corpus; making it corpus-aware is on the roadmap.
DOMAIN_KEYWORDS = frozenset(
    {
        "cnn", "rnn", "lstm", "gru", "gan", "vae", "bert", "gpt",
        "svm", "pca", "lda", "knn", "mlp", "ann", "sgd", "adam",
        "backpropagation", "backprop", "softmax", "sigmoid", "relu",
        "convolution", "pooling", "stride", "padding", "kernel",
        "dropout", "normalization", "batchnorm", "regularization",
        "transformer", "attention", "encoder", "decoder",
        "gradient", "derivative", "derivation", "formula", "equation",
        "theorem", "proof", "lemma", "definition", "notation",
        "matrix", "vector", "eigenvalue", "eigenvector", "hessian",
        "convex", "concave", "optimization", "objective", "loss",
        "cost", "error", "bias", "variance", "weight", "parameter",
        "train", "validation", "overfitting", "underfitting",
        "hyperparameter", "learning", "rate", "epoch", "batch",
        "classifier", "regressor", "clustering", "dimension",
    }
)  # fmt: skip

QUESTION_WORDS = frozenset(
    {
        "what", "how", "why", "when", "where", "which",
        "describe", "explain", "define", "compare", "contrast",
        "prove", "derive", "show", "compute", "calculate",
    }
)  # fmt: skip


def is_valid_question(question: str) -> bool:
    """Cheap heuristic guardrail that rejects inputs such as ``"test"``,
    ``"hello"`` or clearly off-topic short questions before any retrieval."""
    q = question.strip().lower()
    if len(q) < 4:
        return False

    tokens = re.findall(r"[a-zA-Z]+", q)
    long_tokens = [t for t in tokens if len(t) >= 3]
    if any(t in DOMAIN_KEYWORDS for t in tokens):
        return True

    has_q_word = any(t in QUESTION_WORDS for t in tokens)
    has_domain_word = any(t in DOMAIN_KEYWORDS for t in tokens)

    if has_q_word and has_domain_word:
        return True

    # A question word without domain vocabulary needs enough substance,
    # e.g. "How to make pizza" (3 tokens) -> False.
    if has_q_word and not has_domain_word:
        return len(long_tokens) >= 5

    # Allow inputs containing digits (formulas, exercise numbers).
    if any(ch.isdigit() for ch in q):
        return True
    return len(long_tokens) >= 3


def rag_answer(
    question: str, vectorstore: FAISS, chat_history: ChatHistory
) -> tuple[str, list[Document]]:
    """Main pipeline.

    1. Reject questions that fail the guardrail (no retrieval, no quiz).
    2. Retrieve top-k slides and generate a cited answer.
    3. Append a self-quiz only when retrieval and the answer both look sound.
    """
    if not is_valid_question(question):
        base_msg = (
            f'I cannot answer the question "{question}" because it is not a meaningful or '
            "specific question about the indexed slides."
        )
        suggest = (
            "Please ask a concrete question about the slide content, "
            'for example: "What is backpropagation?" or "How is PCA used in this course?".'
        )
        answer = base_msg + " " + suggest

        if settings.quiz_enabled:
            answer += (
                "\n\nSelf-Quiz:\n"
                "(Not available: the question is not a valid lecture-related question.)"
            )

        return answer, []

    retriever = get_retriever(vectorstore)
    retrieved_docs: list[Document] = retriever.invoke(question)
    context = format_context_with_sources(retrieved_docs)

    answer = call_llm(question, context, chat_history)

    if settings.quiz_enabled:
        lower_answer = answer.lower()
        no_retrieval = (not retrieved_docs) or (not context.strip())
        cannot_answer = "cannot answer" in lower_answer

        if no_retrieval or cannot_answer:
            answer += (
                "\n\nSelf-Quiz:\n"
                "(Not available: no relevant slides were retrieved or the question is not "
                "covered by the slides.)"
            )
        else:
            quiz = generate_self_quiz(question, context)
            answer = answer + "\n\n" + quiz

    return answer, retrieved_docs
