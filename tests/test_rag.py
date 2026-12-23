from dataclasses import replace

import httpx
import ollama
import pytest

from citedeck.errors import CiteDeckError
from citedeck.ingestion.loader import Slide
from citedeck.rag import llm, pipeline
from citedeck.rag.citations import match_citations, parse_citations
from citedeck.rag.followup import only_answer
from citedeck.rag.guardrail import is_on_topic
from citedeck.rag.pipeline import answer_question, format_quiz, is_refusal
from citedeck.rag.prompts import answer_prompts, quiz_prompts

QUIZ = """Q: What does the learning rate control?
A) The step size
B) The batch size
C) The loss
D) The epoch
Correct Answer: A
Explanation: It scales each step (Lec 02, Slide 3)."""


def fake_ollama(monkeypatch, answer, quiz=QUIZ, rewritten=""):
    """Replace the Ollama client. Returns the list of prompts it receives."""
    calls = []

    def chat(model, messages, options, stream):
        system = messages[0]["content"]
        calls.append("\n".join(m["content"] for m in messages))
        reply = answer
        if "exam question writer" in system:
            reply = quiz
        elif messages[-1]["role"] == "assistant":
            reply = rewritten
        if isinstance(reply, Exception):
            raise reply
        for i in range(0, len(reply), 3):
            yield {"message": {"content": reply[i : i + 3]}}

    monkeypatch.setattr(llm.ollama, "chat", chat)
    return calls


# -- guardrail


@pytest.mark.parametrize(
    "question",
    [
        "What is early stopping?",
        "What are epochs?",
        "What is detached HEAD?",
        "explain rebase",
        "what is the learnign rate",
        "derive equation 3.2",
        "什么是梯度下降？",
    ],
)
def test_guardrail_accepts(question, sample_index):
    assert is_on_topic(question, sample_index.vocabulary)


@pytest.mark.parametrize(
    "question", ["", "?!", "hi", "test", "hello there", "how to make a pizza", "what is it"]
)
def test_guardrail_rejects(question, sample_index):
    assert not is_on_topic(question, sample_index.vocabulary)


def test_guardrail_accepts_every_benchmark_question(sample_index):
    from citedeck.evaluation.retrieval import load_questions
    from conftest import REPO_ROOT

    for q in load_questions(REPO_ROOT / "data/benchmarks/sample_questions.json"):
        assert is_on_topic(q["question"], sample_index.vocabulary), q["question"]


# -- citations


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("One (Lec 02, Slide 3).", [("Lec 02", 3)]),
        ("Two (Lec 1, Slide 2; Lec 2, Slide 5).", [("Lec 1", 2), ("Lec 2", 5)]),
        ("Range (Git Internals, Slides 3-5, 8)", [("Git Internals", n) for n in (3, 4, 5, 8)]),
        ("Pair (Lec 1, Slides 2 and 4)", [("Lec 1", 2), ("Lec 1", 4)]),
        ("[Source: Lec 02, Slide 3]", [("Lec 02", 3)]),
        ("中文（Lec 02，Slide 3）。", [("Lec 02", 3)]),
        ("Decorated (<Git Internals>, Slide 2)", [("Git Internals", 2)]),
        ("Repeated (Lec 1, Slide 2) (Lec 1, Slide 2)", [("Lec 1", 2)]),
        ("No citation, just a slide.", []),
    ],
)
def test_parse_citations(text, expected):
    assert parse_citations(text) == expected


def test_match_citations():
    a = Slide("text", "Lec 02", 3, "a.pdf")
    b = Slide("text", "Git Internals", 4, "b.pdf")
    answer = "As shown in Lec 2, Slide 3. Also (git internals, Slide 4) and (Lec 09, Slide 40)."
    cited, unknown = match_citations(answer.replace("Lec 2", "Lec 02"), [a, b])
    assert cited == [a, b]
    assert unknown == ["Lec 09, Slide 40"]
    assert match_citations("(Lecture 2, Slide 3)", [a, b]) == ([a], [])
    assert match_citations("根据Lec 02, Slide 3，", [a, b]) == ([a], [])


# -- model output


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<think>hmm</think>\nAnswer", "Answer"),
        ("the tag was in the template</think>Answer", "Answer"),
        ("<think>still going", ""),
        ("<thi", ""),
        ("Answer", "Answer"),
    ],
)
def test_strip_reasoning(raw, expected):
    assert llm.strip_reasoning(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("cost $x^2$ and $$y$$", r"cost \(x^2\) and $$y$$"),
        ("costs $5 and $10", "costs $5 and $10"),
        ("$a$ or $b$", r"\(a\) or \(b\)"),
        (r"escaped \$x\$", r"escaped \$x\$"),
    ],
)
def test_normalize_math(raw, expected):
    assert llm.normalize_math(raw) == expected


def test_format_quiz_hides_the_solution():
    question, _, solution = format_quiz("Okay, here is a question:\n\n" + QUIZ).partition(
        "<details>"
    )
    assert question.startswith("**Quiz.** What does the learning rate control?")
    assert "Correct" not in question
    assert "Explanation: It scales each step" in solution
    assert format_quiz("Not available") == ""


def test_format_quiz_with_bold_labels():
    quiz = format_quiz(
        "**Q:** What is $x$?\n**A)** One\n\n**Correct Answer:** A\n**Explanation:** Yes."
    )
    assert quiz.startswith("**Quiz.** What is $x$?\n**A)** One")
    assert "\n\nA\n**Explanation:** Yes." in quiz


@pytest.mark.parametrize(
    "answer",
    [
        "I cannot answer that.",
        "I can’t answer this from the slides.",
        "This is not covered in the slides.",
        "根据幻灯片无法回答。",
    ],
)
def test_is_refusal(answer):
    assert is_refusal(answer)
    assert not is_refusal("The learning rate controls the step size (Lec 02, Slide 3).")


# -- pipeline


def test_prompts_cite_real_slides():
    slides = [Slide("Body", "Lec 02", 4, "a.pdf"), Slide("More", "Q3 review", 1, "b.pdf")]
    for build in (answer_prompts, quiz_prompts):
        prompt = "\n".join(m["content"] for m in build("Why?", slides, "statistics"))
        assert "for statistics." in prompt
        assert "for example (Lec 02, Slide 4) or (Q3 review, Slide 1)" in prompt
        assert "[Source: Lec 02, Slide 4]\nBody\n\n[Source: Q3 review, Slide 1]\nMore" in prompt
    # The model repeats placeholders like <deck> word for word.
    assert not any("<" in m["content"] for m in answer_prompts("Why?", slides, "statistics"))


def test_off_topic_question_never_reaches_the_model(monkeypatch, sample_index):
    calls = fake_ollama(monkeypatch, "unused")
    (reply,) = answer_question("how to make a pizza", sample_index)
    assert "Git Internals, Lec 01, Lec 02" in reply.text
    assert calls == reply.retrieved == []


def test_answer_with_quiz(monkeypatch, sample_index):
    calls = fake_ollama(monkeypatch, "<think>hidden</think>Steps scale with $w$ (Lec 02, Slide 3).")
    replies = list(answer_question("What is the update rule?", sample_index))
    assert len(calls) == 2
    assert not any("hidden" in r.text or "<t" in r.text for r in replies)
    final = replies[-1]
    assert r"\(w\) (Lec 02, Slide 3)." in final.text
    assert [s.citation for s in final.cited] == ["Lec 02, Slide 3"]
    assert "Check this" not in final.text
    assert final.text.endswith("</details>")


@pytest.mark.parametrize(
    ("answer", "warning"),
    [
        ("Made up (Lec 77, Slide 1).", "not shown: Lec 77, Slide 1"),
        ("No source at all.", "no slide citations"),
    ],
)
def test_bad_citations_are_flagged(monkeypatch, sample_index, answer, warning):
    fake_ollama(monkeypatch, answer)
    *_, final = answer_question("What is the update rule?", sample_index)
    assert warning in final.text


def test_refusal_gets_no_quiz(monkeypatch, sample_index):
    calls = fake_ollama(monkeypatch, "I cannot answer that from the slides.")
    *_, final = answer_question("What is the update rule?", sample_index)
    assert len(calls) == 1
    assert final.text == "I cannot answer that from the slides."


def test_quiz_can_be_turned_off(monkeypatch, sample_index):
    monkeypatch.setattr(pipeline, "settings", replace(pipeline.settings, quiz_enabled=False))
    calls = fake_ollama(monkeypatch, "Yes (Lec 02, Slide 3).")
    *_, final = answer_question("What is the update rule?", sample_index)
    assert len(calls) == 1
    assert final.text == "Yes (Lec 02, Slide 3)."


def test_answer_survives_a_failed_quiz(monkeypatch, sample_index):
    fake_ollama(monkeypatch, "Yes (Lec 02, Slide 3).", quiz=httpx.ConnectError("gone"))
    *_, final = answer_question("What is the update rule?", sample_index)
    assert final.text == "Yes (Lec 02, Slide 3)."


@pytest.mark.parametrize(
    ("error", "hint"),
    [
        (httpx.ConnectError("refused"), "ollama serve"),
        (ollama.ResponseError("model not found", 404), "ollama pull"),
        (ollama.ResponseError("out of memory", 500), "out of memory"),
    ],
)
def test_ollama_errors_say_what_to_do(monkeypatch, sample_index, error, hint):
    fake_ollama(monkeypatch, error)
    with pytest.raises(CiteDeckError, match=hint):
        list(answer_question("What is the update rule?", sample_index))


# -- follow-ups

REBASE = "What happens to my commits when I rebase?"
HISTORY = [(REBASE, "They get new hashes (Git Internals, Slide 5).\n\n**Quiz.** Q?")]


def test_follow_up_is_rewritten_before_the_search(monkeypatch, sample_index):
    question = "When should you avoid rebasing commits?"
    calls = fake_ollama(monkeypatch, "Shared ones (Git Internals, Slide 5).", rewritten=question)
    *_, final = answer_question("那什么时候不该用？", sample_index, HISTORY)

    rewrite, answer = calls  # and no quiz
    assert REBASE in rewrite
    assert rewrite.endswith('\n"那什么时候不该用？" means:')
    assert "They get new hashes" in rewrite
    assert "Quiz" not in rewrite
    assert f"Question: {question}" in answer
    assert "那什么时候不该用？" in answer
    assert final.text == (f"> Interpreted as: {question}\n\nShared ones (Git Internals, Slide 5).")
    assert only_answer(final.text) == "Shared ones (Git Internals, Slide 5)."


def test_clear_question_shows_no_interpretation(monkeypatch, sample_index):
    fake_ollama(monkeypatch, "Yes (Git Internals, Slide 4).", rewritten="What is detached HEAD?")
    *_, final = answer_question("what is detached HEAD", sample_index, HISTORY)
    assert final.text == "Yes (Git Internals, Slide 4)."


def test_failed_rewrite_falls_back_to_the_previous_question(monkeypatch, sample_index):
    fake_ollama(monkeypatch, "Yes (Git Internals, Slide 5).", rewritten="")
    *_, final = answer_question("Why?", sample_index, HISTORY)
    assert final.text.startswith(f"> Interpreted as: {REBASE} Why?")


@pytest.mark.parametrize("message", ["thanks", "B)"])
def test_small_talk_is_not_rewritten(monkeypatch, sample_index, message):
    calls = fake_ollama(monkeypatch, "unused")
    list(answer_question(message, sample_index, HISTORY))
    assert calls == []
