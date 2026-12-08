import pytest
from langchain_core.documents import Document

from citedeck.rag import pipeline
from citedeck.rag.pipeline import (
    format_context_with_sources,
    is_valid_question,
    promote_single_dollar_to_double,
    rag_answer,
)


@pytest.mark.parametrize(
    "question",
    [
        "What is backpropagation?",
        "Explain the bias variance tradeoff",
        "gradient descent step",
        "derive equation 3.2",
        "hinge loss for svm",
    ],
)
def test_guardrail_accepts(question):
    assert is_valid_question(question)


@pytest.mark.parametrize(
    "question",
    ["", "hi", "test", "hello", "how to make a pizza", "what is it"],
)
def test_guardrail_rejects(question):
    assert not is_valid_question(question)


def test_format_context_with_sources():
    docs = [
        Document(page_content=" Slide body \n", metadata={"lecture": "Lec 02", "page": 4}),
        Document(page_content="No metadata", metadata={}),
    ]
    assert format_context_with_sources(docs) == (
        "[Source: Lec 02, Slide 4]\nSlide body\n\n[Source: Unknown, Slide ?]\nNo metadata"
    )


def test_promote_single_dollar_to_double():
    assert promote_single_dollar_to_double("cost $x^2$ and $$y$$") == "cost $$x^2$$ and $$y$$"


class _FakeRetriever:
    def __init__(self, docs):
        self._docs = docs

    def invoke(self, _query):
        return self._docs


class _FakeStore:
    def __init__(self, docs):
        self._docs = docs

    def as_retriever(self, search_kwargs):
        assert search_kwargs == {"k": pipeline.settings.top_k}
        return _FakeRetriever(self._docs)


def _fake_chat(reply_answer, reply_quiz="Self-Quiz:\nQ: ...\nCorrect Answer: A"):
    calls = []

    def chat(model, messages):
        calls.append(messages)
        system = messages[0]["content"]
        content = reply_quiz if "exam question writer" in system else reply_answer
        return {"message": {"content": content}}

    return chat, calls


DOC = Document(page_content="w <- w - eta * grad", metadata={"lecture": "Lec 02", "page": 2})


def test_rag_answer_rejects_invalid_question_without_llm(monkeypatch):
    chat, calls = _fake_chat("unused")
    monkeypatch.setattr(pipeline.ollama, "chat", chat)
    answer, docs = rag_answer("test", _FakeStore([DOC]), chat_history=[])
    assert docs == []
    assert calls == []
    assert "Self-Quiz:\n(Not available" in answer


def test_rag_answer_with_quiz(monkeypatch):
    chat, calls = _fake_chat("<think>reasoning</think>Step with $\\eta$ (Lec 02, Slide 2).")
    monkeypatch.setattr(pipeline.ollama, "chat", chat)
    answer, docs = rag_answer("What is the gradient update?", _FakeStore([DOC]), [])
    assert docs == [DOC]
    assert len(calls) == 2  # answer + quiz
    assert "<think>" not in answer
    assert "$$\\eta$$" in answer
    assert answer.endswith("Correct Answer: A")
    assert "[Source: Lec 02, Slide 2]" in calls[0][1]["content"]


def test_rag_answer_skips_quiz_when_model_cannot_answer(monkeypatch):
    chat, calls = _fake_chat("I cannot answer that from the context.")
    monkeypatch.setattr(pipeline.ollama, "chat", chat)
    answer, _ = rag_answer("What is the gradient update?", _FakeStore([DOC]), [])
    assert len(calls) == 1
    assert "(Not available: no relevant slides" in answer


def test_prompts_use_configured_domain(monkeypatch):
    from citedeck.rag import prompts

    assert "for Intro to Databases." in prompts.answer_system_prompt("Intro to Databases")
    assert "Machine" not in prompts.answer_system_prompt("x") + prompts.quiz_system_prompt("x")
