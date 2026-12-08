"""Prompt templates.

Wording is kept identical to the original course prototype; only the
hard-coded course name was replaced by the configurable ``domain_name``.
"""

from __future__ import annotations

_FORMATTING_RULES = (
    "Formatting Rules:\n"
    "1. Use LaTeX formatting for ALL mathematical expressions, variables, and formulas.\n"
    "2. Enclose inline math in double dollar signs (e.g., $$x^2$$).\n"
    "3. Enclose independent formulas in double dollar signs (e.g., $$y = mx + b$$).\n"
    "4. Do NOT use Unicode mathematical characters (like 𝒘, 𝑧); "
    "use standard LaTeX syntax instead."
)


def answer_system_prompt(domain_name: str) -> str:
    return (
        f"You are a teaching assistant for {domain_name}. "
        "You must answer strictly based on the provided lecture context. "
        "If the answer is not in the context, say you cannot answer. "
        "At the end of each sentence, you MUST cite the source in the format (Lec X, Slide Y)."
        + _FORMATTING_RULES
    )


def answer_user_prompt(question: str, context: str) -> str:
    return (
        "Context information is below. Each context block has a source ID.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer in English. Be concise and precise. "
        "For every sentence you write, append a citation in the form (Lec X, Slide Y)."
    )


def quiz_system_prompt(domain_name: str) -> str:
    return (
        f"You are a strict exam question writer for {domain_name}. "
        "You must write ONE simple multiple-choice question strictly based on the provided "
        "context. "
        "Do NOT use any knowledge outside the context. "
        "Your explanation MUST cite sources like (Lec X, Slide Y). "
        "If the context does not support a good question, say 'Not available'." + _FORMATTING_RULES
    )


def quiz_user_prompt(question: str, context: str) -> str:
    return (
        "Context information is below. Each context block has a source ID.\n\n"
        f"Context:\n{context}\n\n"
        f"User question (for topic): {question}\n\n"
        "Generate EXACTLY in this format:\n"
        "Self-Quiz:\n"
        "Q: <one question>\n"
        "A) <option A>\n"
        "B) <option B>\n"
        "C) <option C>\n"
        "D) <option D>\n"
        "Correct Answer: <A/B/C/D>\n"
        "Explanation: <2-4 sentences, each sentence ends with a citation (Lec X, Slide Y)>\n"
    )
