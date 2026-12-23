from __future__ import annotations

from citedeck.ingestion.loader import Slide
from citedeck.rag.llm import Message

_MATH = "Write math in LaTeX, with $...$ inline and $$...$$ for standalone formulas."


def _message(role: str, content: str) -> Message:
    return {"role": role, "content": content}


def _examples(slides: list[Slide]) -> str:
    # Real labels from this very prompt. Given a template like "(<deck>, Slide <n>)",
    # deepseek-r1:8b copies the placeholders into its answer.
    return " or ".join(f"({s.citation})" for s in slides[:2])


def _context(slides: list[Slide]) -> str:
    return "\n\n".join(f"[Source: {s.citation}]\n{s.text}" for s in slides)


def answer_prompts(
    question: str, slides: list[Slide], domain: str, asked_as: str = ""
) -> list[Message]:
    """Messages asking for the answer.

    ``asked_as`` is what the user typed, when ``question`` is a rewritten follow-up.
    """
    language = f'this message: "{asked_as}"' if asked_as else "the question."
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
        "Be concise and precise. Remember the source after every sentence. "
        f"Answer in the language of {language}"
    )
    return [_message("system", system), _message("user", user)]


def quiz_prompts(question: str, slides: list[Slide], domain: str) -> list[Message]:
    """Messages asking for the quiz."""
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
    return [_message("system", system), _message("user", user)]


_TALK = [("What does photosynthesis need?", "It needs light and water. (Biology, Slide 2)")]

# One of each kind. Without the last two, the model drags the old subject into new questions.
_REWRITES = [
    ("why?", "Why does photosynthesis need light and water?"),
    ("what does the second one do?", "What does water do in photosynthesis?"),
    ("What is a black hole?", "What is a black hole?"),
    ("什么是黑洞？", "What is a black hole?"),
]


def rewrite_prompts(
    question: str, history: list[tuple[str, str]], slide_text: str
) -> list[Message]:
    """Messages asking to turn a follow-up into a question that stands on its own."""

    def ask(talk: list[tuple[str, str]], last: str) -> Message:
        lines = [f"User: {q}\nAssistant: {a}" for q, a in talk]
        return _message("user", "\n\n".join([*lines, f"Last message: {last}"]))

    system = (
        "Rewrite the last message as a question that makes sense without the conversation. "
        "If it starts a new subject, leave the old one out. "
        "Write the question in the language of the slides, even if the user writes in another "
        f"one. The slides look like this: {slide_text}"
    )
    messages = [_message("system", system)]
    for last, rewritten in _REWRITES:
        messages += [ask(_TALK, last), _message("assistant", f'"{last}" means: {rewritten}')]
    # The unfinished reply makes the model complete the line right away. deepseek-r1:8b
    # reasons first otherwise, even with think=False.
    return [*messages, ask(history, question), _message("assistant", f'"{question}" means:')]
