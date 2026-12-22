"""Question in, cited answer and quiz out."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

from citedeck.config import settings
from citedeck.errors import CiteDeckError
from citedeck.ingestion.index import SlideIndex
from citedeck.ingestion.loader import Slide
from citedeck.rag import llm, prompts
from citedeck.rag.citations import match_citations
from citedeck.rag.followup import History, rewrite
from citedeck.rag.guardrail import is_on_topic, is_small_talk

logger = logging.getLogger(__name__)

_REFUSAL = re.compile(
    r"\b(cannot|can't|can not|could not|unable to)\s+(\w+\s+)?(answer|be answered)"
    r"|\bnot (covered|mentioned|discussed|addressed|provided) (in|by) the (given |provided )?"
    r"(slides|context)"
    r"|(无法|不能)回答",
    re.IGNORECASE,
)
# Models like to add an introduction and to put the labels in bold.
_QUESTION_LINE = re.compile(r"^[\s*#]*q(uestion)?[\s*]*:[\s*]*", re.IGNORECASE | re.MULTILINE)
_ANSWER_LINE = re.compile(r"^[\s*#]*correct answer[\s*:]*", re.IGNORECASE | re.MULTILINE)


@dataclass
class Reply:
    text: str
    retrieved: list[Slide] = field(default_factory=list)
    cited: list[Slide] = field(default_factory=list)


def is_refusal(answer: str) -> bool:
    return bool(_REFUSAL.search(answer.replace("’", "'")))


def format_quiz(raw: str) -> str:
    """Lay the quiz out in Markdown with the solution folded away."""
    parts = _ANSWER_LINE.split(raw, maxsplit=1)
    if len(parts) < 2:  # "Not available", or the model ignored the layout
        return ""
    question, solution = parts
    question = _QUESTION_LINE.split(question)[-1].strip()
    letter, _, explanation = solution.partition("\n")
    return (
        f"**Quiz.** {question}\n\n<details><summary>Show the answer</summary>\n\n"
        f"{letter.strip(' *')}\n{explanation.strip()}\n\n</details>"
    )


def _off_topic_message(question: str, decks: list[str]) -> str:
    shown = ", ".join(decks[:10]) + (", ..." if len(decks) > 10 else "")
    return (
        f'Nothing in the slides matches "{question.strip()}". '
        f"Try a question that names a term from them.\n\nIndexed decks: {shown}"
    )


def _citation_note(cited: list[Slide], unknown: list[str]) -> str:
    if unknown:
        return (
            f"\n\n> **Check this:** the model cited slides it was not shown: {'; '.join(unknown)}."
        )
    if not cited:
        return "\n\n> **Check this:** the model gave no slide citations for this answer."
    return ""


def answer_question(
    question: str, index: SlideIndex, history: History | None = None
) -> Iterator[Reply]:
    """Yield the reply as it is written. The last item is the complete one."""
    asked_as = header = ""
    if history and not is_small_talk(question):
        yield Reply("*Reading your follow-up...*")
        asked_as, question = question, rewrite(question, history, index)
        if question.rstrip(" ?？").lower() != asked_as.rstrip(" ?？").lower():
            header = f"> Interpreted as: {question}\n\n"

    if not is_on_topic(question, index.vocabulary):
        yield Reply(_off_topic_message(question, index.decks))
        return

    retrieved = index.search(question, settings.top_k)
    yield Reply(f"{header}*Reading the slides...*", retrieved)

    answer = ""
    for answer in llm.stream_chat(
        *prompts.answer_prompts(question, retrieved, settings.domain_name, asked_as)
    ):
        if answer:
            yield Reply(header + answer, retrieved)

    if not answer:
        yield Reply("The model returned an empty answer. Try asking again.", retrieved)
        return

    cited, unknown = match_citations(answer, retrieved)
    if is_refusal(answer):
        yield Reply(header + answer, retrieved, cited)
        return
    answer = header + answer + _citation_note(cited, unknown)
    if history or not settings.quiz_enabled:
        yield Reply(answer, retrieved, cited)
        return

    yield Reply(f"{answer}\n\n*Writing a quiz question...*", retrieved, cited)
    try:
        raw = llm.chat(*prompts.quiz_prompts(question, retrieved, settings.domain_name))
    except CiteDeckError as e:  # the answer is already there, don't throw it away
        logger.warning("No quiz: %s", e)
        raw = ""
    if quiz := format_quiz(raw):
        answer += f"\n\n{quiz}"
    yield Reply(answer, retrieved, cited)
