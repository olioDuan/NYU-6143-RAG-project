"""Thin wrapper around the Ollama client."""

from __future__ import annotations

import re
from collections.abc import Iterator

import httpx
import ollama

from citedeck.config import settings
from citedeck.errors import CiteDeckError

Message = dict[str, str]


def strip_reasoning(text: str) -> str:
    """Drop the ``<think>`` part of a reply, finished or not.

    Some chat templates put the opening tag in the prompt, in which case only
    ``</think>`` shows up here.
    """
    text = text.strip()
    if "</think>" in text:
        return text.rpartition("</think>")[2].strip()
    if text.startswith("<think>") or "<think>".startswith(text):  # maybe still mid-tag
        return ""
    return text


def normalize_math(text: str) -> str:
    r"""Rewrite inline ``$x$`` as ``\(x\)``.

    The UI only treats ``\(...\)`` as inline math because a bare ``$`` delimiter
    would also swallow "costs $5 and $10".
    """
    return re.sub(r"(?<![\$\\])\$(?=[^\s$])([^$\n]*?[^\s$\\])\$(?![\d$])", r"\\(\1\\)", text)


def stream_chat(messages: list[Message], **options) -> Iterator[str]:
    """Yield the reply so far, each time it grows. Empty while the model is thinking."""
    raw = ""
    try:
        for part in ollama.chat(
            model=settings.llm_model,
            messages=messages,
            # Ollama silently cuts prompts longer than its context window, and its default
            # is tight for eight slides plus the model's reasoning. Keep it the same for
            # every call, because changing it reloads the model.
            options={"num_ctx": settings.num_ctx, **options},
            stream=True,
        ):
            raw += part["message"]["content"] or ""
            yield normalize_math(strip_reasoning(raw))
    except (ConnectionError, httpx.ConnectError):
        raise CiteDeckError(
            "Can't reach Ollama. Start the desktop app or run `ollama serve`, then try again."
        ) from None
    except ollama.ResponseError as e:
        if e.status_code == 404:
            raise CiteDeckError(
                f"Ollama doesn't have {settings.llm_model} yet. "
                f"Run `ollama pull {settings.llm_model}`."
            ) from None
        raise CiteDeckError(f"Ollama returned an error: {e.error}") from None


def chat(messages: list[Message], **options) -> str:
    text = ""
    for text in stream_chat(messages, **options):  # noqa: B007
        pass
    return text
