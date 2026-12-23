"""Decide whether a question is worth sending to the model.

The check runs against the words found in the indexed decks, so it follows
whatever subject you load. It leans towards letting questions through: the prompt
already tells the model to refuse what the slides don't cover, while a wrong
rejection here leaves the user stuck.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from difflib import get_close_matches

_SMALL_TALK = frozenset("hello hey hi ok okay test testing thank thanks yes no you there".split())

# Words that appear in any question and say nothing about its topic.
_FILLER = frozenset(
    """
    a about all am an and any are as at be been by can compare compute could define
    derive describe did difference do does example explain find for from get give had
    has have how i in into is it its know like list make many me mean more much my need
    not of on or our please prove show should so some tell that the their them then
    there these they thing this to use used using want was we were what when where
    which who why will with work works would you your
    """.split()
)

_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def _in_vocabulary(word: str, vocabulary: Collection[str]) -> bool:
    if word in vocabulary:
        return True
    if word.endswith("s") and word[:-1] in vocabulary:
        return True
    if len(word) < 4:
        return False
    # "backprop" / "backpropagation", then plain typos.
    if any(len(v) >= 4 and (v.startswith(word) or word.startswith(v)) for v in vocabulary):
        return True
    return bool(get_close_matches(word, vocabulary, n=1, cutoff=0.85))


def is_small_talk(message: str) -> bool:
    """True for "thanks", "ok", or a bare "B" typed in reply to the quiz."""
    words = re.findall(r"[^\W\d_]+", message.lower())
    return all(w in _SMALL_TALK or len(w) == 1 for w in words)


def is_on_topic(question: str, vocabulary: Collection[str]) -> bool:
    # Chinese, Japanese and Korean have no spaces to split on. Leave those to retrieval.
    if len(_CJK.findall(question)) >= 2:
        return True

    if is_small_talk(question):
        return False
    if any(ch.isdigit() for ch in question):  # "exercise 3.2", "E = mc^2"
        return True
    words = re.findall(r"[^\W\d_]+", question.lower())
    return any(_in_vocabulary(w, vocabulary) for w in words if w not in _FILLER)
