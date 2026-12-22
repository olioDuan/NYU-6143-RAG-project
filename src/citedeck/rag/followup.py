"""Turn a follow-up like "why?" into a question that makes sense on its own."""

from __future__ import annotations

import re

from citedeck.ingestion.index import SlideIndex
from citedeck.rag import llm, prompts

History = list[tuple[str, str]]  # (what the user typed, what the chat shows as the reply)

TURNS = 3


def only_answer(reply: str) -> str:
    """Remove what the app adds around an answer: how it was read, warnings, the quiz."""
    reply = re.sub(r"^> Interpreted as: .*\n+", "", reply)
    return re.split(r"\n\n(?:> \*\*Check this|\*\*Quiz\.)", reply)[0].strip()


def rewrite(question: str, history: History, index: SlideIndex) -> str:
    turns = [(q, only_answer(a)[:1500]) for q, a in history[-TURNS:]]
    slide = max((s.text for s in index.slides), key=len)[:200]
    system, user = prompts.rewrite_prompts(question, turns, slide)
    rewritten = llm.chat(system, user, start="Question:").partition("\n")[0].strip(' "*')
    return rewritten or f"{history[-1][0]} {question}"
