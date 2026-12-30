"""Measure retrieval on questions.json. With --answers, also print the LLM answers to check by hand."""
import json, sys
from ask import K, answer, retrieve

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
    ranks = []
    for q in questions:
        if not q["articles"]:                    # unanswerable: there is no right chunk to find
            continue
        rank = first_rank(retrieve(q["question"], DEPTH), q["articles"])
        ranks.append(rank)
        print(f"{q['id']:>2}  {q['type']:<12} rank {rank or f'>{DEPTH}':<4} {q['question']}")
    print(f"\n{len(ranks)} questions   recall@{K} = {recall_at_k(ranks, K):.2f}   MRR@{DEPTH} = {mrr(ranks):.2f}")

    if "--answers" in sys.argv:
        for q in questions:
            print(f"\n--- {q['id']} {q['question']}\nEXPECTED: {q['answer']} {q['articles']}")
            print("ANSWER:  ", answer(q["question"], retrieve(q["question"])), flush=True)
