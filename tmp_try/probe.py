import time, ollama
from citedeck.ingestion.index import SlideIndex
ix = SlideIndex.load(); long = max((s.text for s in ix.slides), key=len)[:200]; first = ix.slides[0].text[:200]
G = [("What happens to my commits when I rebase?", "Git copies the commits onto a new base, so their hashes change (Git Internals, Slide 5)."),
     ("那什么时候不该用？", "应该避免对别人已经拉取的提交使用 rebase。(Git Internals, Slide 5)")]
E = [("What are the stopping criteria for gradient descent?", "Stop when the gradient norm falls below a tolerance, or when validation loss stops improving (early stopping). (Lec 02, Slide 5)")]
CASES = [(G[:1],"那什么时候不该用？"),(G,"how is that different from a merge?"),(G,"What is early stopping?"),(G,"how to make a pizza"),(G,"什么是梯度下降？"),
         (E,"explain the second one more simply"),(E,"Why?"),(E,"What does a commit object contain?"),(E,"What does detached HEAD mean?")]
from citedeck.rag.followup import rewrite
from citedeck.rag.pipeline import answer_question
CASES += [(G,"why?"),(E,"为什么？"),(E,"那第一点呢？"),(E,"tell me more about the first"),(G,"and is it safe on my own branch?")]
for n in (1,):
    for h, q in CASES:
        t=time.time(); r=rewrite(q,h,ix); print(f"{n} {time.time()-t:4.0f}s  {q}  =>  {r!r}", flush=True)
for h, q in [(G,"什么是梯度下降？"),(G[:1],"那什么时候不该用？"),(E,"为什么？")]:
    for r in answer_question(q, ix, h): pass
    print("ANSWER", q, "=>", repr(r.text), [s.citation for s in r.cited], flush=True)
