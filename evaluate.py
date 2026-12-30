"""Measure retrieval on questions.json. With --answers, also print the LLM answers to check by hand."""
import json, sys
from ask import K, answer, retrieve
from search import hybrid_search, keyword_search, rerank_search, vector_search

DEPTH = 20                  # look deeper than K, to see how far a missed article is

def first_rank(chunks, articles):
    """Position (from 1) of the first chunk from an expected article. None if there is none."""
    for rank, c in enumerate(chunks, start=1):
        if c["article"] in articles:
            return rank
    return None

def recall_at_k(ranks, k):
    """Share of questions with an expected article in the top k (also called hit rate)."""
    return sum(r is not None and r <= k for r in ranks) / len(ranks)

def mrr(ranks):
    """Mean of 1/rank: 1 if the right article is first, 0.5 if second, 0 if not found."""
    return sum(1 / r for r in ranks if r) / len(ranks)

if __name__ == "__main__":
    questions = json.load(open("questions.json", encoding="utf-8"))
    answerable = [q for q in questions if q["articles"]]     # the others have no right chunk to find
    searches = {"vector": vector_search, "bm25": keyword_search, "hybrid": hybrid_search,
                "rerank": rerank_search}
    ranks = {name: [first_rank(search(q["question"], DEPTH), q["articles"]) for q in answerable]
             for name, search in searches.items()}

    print("RANK OF THE RIGHT ARTICLE (- = not in the first 20)")
    print(f"{'':<17}" + "".join(f"{name:<8}" for name in searches))
    for i, q in enumerate(answerable):
        print(f"{q['id']:>2}  {q['type']:<13}" + "".join(f"{ranks[n][i] or '-':<8}" for n in searches) + q["question"])
    print(f"\n{len(answerable)} questions")
    for name, r in ranks.items():
        print(f"{name:<8} recall@{K} = {recall_at_k(r, K):.2f}   MRR@{DEPTH} = {mrr(r):.2f}")

    if "--answers" in sys.argv:
        for q in questions:
            print(f"\n--- {q['id']} {q['question']}\nEXPECTED: {q['answer']} {q['articles']}")
            print("ANSWER:  ", answer(q["question"], retrieve(q["question"])), flush=True)
