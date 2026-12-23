from __future__ import annotations

from citedeck.ingestion.loader import Slide

_MATH = "Write math in LaTeX, with $...$ inline and $$...$$ for standalone formulas."


def _examples(slides: list[Slide]) -> str:
    # Real labels from this very prompt. Given a template like "(<deck>, Slide <n>)",
    # deepseek-r1:8b copies the placeholders into its answer.
    return " or ".join(f"({s.citation})" for s in slides[:2])


def _context(slides: list[Slide]) -> str:
    return "\n\n".join(f"[Source: {s.citation}]\n{s.text}" for s in slides)


def answer_prompts(question: str, slides: list[Slide], domain: str) -> tuple[str, str]:
    """System and user prompt for the answer."""
    system = (
        f"You are a teaching assistant for {domain}. "
        "Answer strictly from the slides you are given. "
        "End every sentence with the source of the slide it is based on, in parentheses, "
        f"for example {_examples(slides)}. "
        "If the slides do not contain the answer, just say you cannot answer. "
        f"{_MATH}"
    )
    user = (
        f"Slides:\n{_context(slides)}\n\n"
        f"Question: {question}\n\n"
        "Be concise and precise, and answer in the language of the question. "
        "Remember the source after every sentence."
    )
    return system, user


def quiz_prompts(question: str, slides: list[Slide], domain: str) -> tuple[str, str]:
    """System and user prompt for the quiz."""
    system = (
        f"You are a strict exam question writer for {domain}. "
        "Write ONE simple multiple-choice question that can be answered from the given slides "
        "alone. "
        f"If they do not support a good question, reply 'Not available'. {_MATH}"
    )
    user = (
        f"Slides:\n{_context(slides)}\n\n"
        f"The reader just asked: {question}\n\n"
        "Write the quiz in the language of that question, but keep these labels and this layout:\n"
        "Q: <one question>\n"
        "A) <option A>\n"
        "B) <option B>\n"
        "C) <option C>\n"
        "D) <option D>\n"
        "Correct Answer: <A/B/C/D>\n"
        "Explanation: <2-4 sentences, each ending with its source, "
        f"for example {_examples(slides)}>\n"
    )
    return system, user
