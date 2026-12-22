from __future__ import annotations

from citedeck.ingestion.loader import Slide

_MATH = "Write math in LaTeX, with $...$ inline and $$...$$ for standalone formulas."


def _examples(slides: list[Slide]) -> str:
    # Real labels from this very prompt. Given a template like "(<deck>, Slide <n>)",
    # deepseek-r1:8b copies the placeholders into its answer.
    return " or ".join(f"({s.citation})" for s in slides[:2])


def _context(slides: list[Slide]) -> str:
    return "\n\n".join(f"[Source: {s.citation}]\n{s.text}" for s in slides)


def answer_prompts(
    question: str, slides: list[Slide], domain: str, asked_as: str = ""
) -> tuple[str, str]:
    """System and user prompt for the answer.

    ``asked_as`` is what the user typed, when ``question`` is a rewritten follow-up.
    """
    wording = f'The user put it as: "{asked_as}"\n' if asked_as else ""
    language = "that message" if asked_as else "the question"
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
        f"Question: {question}\n{wording}\n"
        f"Be concise and precise, and answer in the language of {language}. "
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


def rewrite_prompts(
    question: str, history: list[tuple[str, str]], slide_text: str
) -> tuple[str, str]:
    """System and user prompt that turn a follow-up into a standalone question."""
    system = (
        "Rewrite the user's last message as one question that makes sense without the "
        "conversation. Replace words like 'it', 'that' or 'the second one' with what they "
        "refer to. If the message is already clear or changes the subject, keep its meaning as "
        "it is and add nothing from the conversation. "
        "Write the question in the language of this slide, even if the user writes in another "
        f"one:\n{slide_text}\n\n"
        "Reply with the question only."
    )
    talk = "\n\n".join(f"User: {q}\nAssistant: {a}" for q, a in history)
    return system, f"{talk}\n\nLast message: {question}"
