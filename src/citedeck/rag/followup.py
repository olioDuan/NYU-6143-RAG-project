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
    messages = prompts.rewrite_prompts(question, turns, slide)
    reply = llm.chat(messages, temperature=0, num_predict=128)
    return reply.partition("\n")[0].strip(' "*') or f"{history[-1][0]} {question}"
