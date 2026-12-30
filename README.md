# F1 regulations assistant (minimal RAG)

Personal learning project. Answers questions on the 2026 F1 Sporting Regulations (FIA, Section B, Issue 07, 25 June 2026) and cites the article. Runs fully locally with Ollama.

    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
    mkdir -p docs && curl -fL -A "Mozilla/5.0" -o docs/f1_2026_sporting.pdf "https://api.fia.com/system/files/documents/fia_2026_f1_regulations_-_section_b_sporting_-_iss_07_-_2026-06-25.pdf"
    ollama pull embeddinggemma && ollama pull qwen2.5-coder:7b
    .venv/bin/python ingest.py
    .venv/bin/python ask.py "What is the pit lane speed limit?"

## Choices
- **Chunks by article**, long ones split at 1,500 characters with 200 overlap: 388 chunks.
- **Pages 93-99 excluded**: rules for 2027-2029 would mix with 2026.
- **embeddinggemma**: multilingual, indexes everything in about 25 s. bge-m3 gave NaN errors on this GPU and took over 2 minutes.
- **Hybrid search**: Chroma (cosine similarity) finds the meaning, BM25 finds exact words and codes. Reciprocal Rank Fusion joins the two lists by position, because their scores are on different scales.
- **Top 5** chunks go to the LLM. Temperature 0.

## Evaluation
`evaluate.py` runs the questions in `questions.json`: 13 with an answer in the document, used for retrieval, and 2 without.

| Retrieval | recall@5 | recall@10 | MRR@20 |
|---|---|---|---|
| Vector search (baseline) | 0.85 (11/13) | 1.00 (13/13) | 0.81 |
| BM25 | 0.69 (9/13) | 0.77 (10/13) | 0.53 |
| **Hybrid (in use)** | **1.00 (13/13)** | 1.00 (13/13) | 0.76 |

The baseline misses two questions about a document code (ranks 6 and 10). Hybrid search moves them to 2 and 3.
The cost: two paraphrased questions go down (1 to 2, and 1 to 5), so MRR is lower. We accept it because the LLM reads all 5 chunks.
One of the 13 hits is fragile: question 6 is 5th only because of a tie. With 20 candidates per list, a chunk found by both searches always beats a chunk found by one, even if that one ranks it first.

Answers, checked by hand on all 15 questions (`evaluate.py --answers`): 13 correct, 1 partly correct, 1 wrong.
- Wrong (13, Italian): "car lengths" became "carrelli" (trolleys).
- Partly correct (9): procedures for the "supply" of tyres, but the article is about how to use them.

In both cases the right article was in the top 5, so the error comes from the LLM, not from the search.

## Limits
- No reranker. BM25 cannot match Italian questions with the English text, except for shared words.
- Small test set: with 13 questions, one question moves recall by about 8 points.
- The LLM is a coding model: its Italian contains wrong words.

The regulations belong to the FIA and are not included in this repository.
