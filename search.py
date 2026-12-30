"""Four ways to search: by meaning (vectors), by exact words (BM25), both (hybrid), and with a reranker."""
import re
from functools import cache
import chromadb
from fastembed.rerank.cross_encoder import TextCrossEncoder
from rank_bm25 import BM25Okapi
from common import COLLECTION, embed_question

CANDIDATES = 20             # how many chunks each search gives to the fusion or to the reranker
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"    # small, English only, runs on the CPU
RRF_K = 60                  # usual value: reduces the distance between the first positions

@cache
def collection():
    return chromadb.PersistentClient("db").get_collection(COLLECTION)

def tokenize(text):
    """Lowercase words. Codes stay whole: "FIA-F1-DOC-079" and "B5.1.1" are one word each."""
    return re.findall(r"\w+(?:[-.]\w+)*", text.lower())

@cache
def keyword_index():
    """BM25 needs the words of every chunk. With 388 chunks it is built in memory at the first search."""
    r = collection().get()
    chunks = [{"id": i, "text": t, **m} for i, t, m in zip(r["ids"], r["documents"], r["metadatas"])]
    return chunks, BM25Okapi([tokenize(c["text"]) for c in chunks])

def vector_search(question, k):
    r = collection().query(query_embeddings=[embed_question(question)], n_results=k)
    return [{"id": i, "text": t, "score": 1 - d, **m} for i, t, m, d in
            zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0])]

def keyword_search(question, k):
    chunks, bm25 = keyword_index()
    scored = zip(chunks, bm25.get_scores(tokenize(question)))
    best = sorted(scored, key=lambda pair: pair[1], reverse=True)[:k]
    return [{**c, "score": float(s)} for c, s in best if s > 0]      # 0 = no word in common

def hybrid_search(question, k):
    """Reciprocal Rank Fusion: each list gives 1 / (RRF_K + rank) to its chunks, then we sum."""
    fused = {}
    for results in (vector_search(question, CANDIDATES), keyword_search(question, CANDIDATES)):
        for rank, c in enumerate(results, start=1):
            entry = fused.setdefault(c["id"], {**c, "score": 0})
            entry["score"] += 1 / (RRF_K + rank)
    return sorted(fused.values(), key=lambda c: c["score"], reverse=True)[:k]

@cache
def reranker():
    return TextCrossEncoder(RERANK_MODEL)

def rerank_search(question, k):
    """The reranker reads question and chunk together. It takes all the candidates of both searches (max 40)."""
    found = vector_search(question, CANDIDATES) + keyword_search(question, CANDIDATES)
    candidates = list({c["id"]: c for c in found}.values())          # one copy of each chunk
    scores = reranker().rerank(question, [c["text"] for c in candidates])
    scored = [{**c, "score": float(s)} for c, s in zip(candidates, scores)]
    return sorted(scored, key=lambda c: c["score"], reverse=True)[:k]
