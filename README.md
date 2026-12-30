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
`evaluate.py` runs the 40 questions in `questions.json`: 36 with an answer in the document, used for retrieval, and 4 without.

| Retrieval | recall@5 | MRR@20 | direct (16) | paraphrased (12) | code (8) |
|---|---|---|---|---|---|
| Vector search | 0.89 (32/36) | **0.82** | 16 | **11** | 5 |
| BM25 | 0.81 (29/36) | 0.71 | 16 | 5 | **8** |
| **Hybrid (in use)** | **0.94 (34/36)** | 0.79 | 16 | 10 | **8** |

The last three columns count the questions with the right article in the top 5.
- Vectors miss codes, BM25 misses paraphrases: they fail on different questions.
- Hybrid search has a cost: a chunk found by both searches always beats a chunk found by one (20 candidates per list, RRF k = 60). So a paraphrase that only the vectors understand goes down: question 17 from 2 to 10.
- Both searches fail question 37 ("The lights procedure was called off once"): vectors rank it 16th, BM25 does not find it.

First test, 15 questions (13 for retrieval): hybrid search improved recall@5 from 0.85 to 1.00. With more questions the value is 0.94, so the first set was too easy.

Answers, checked by hand on those 15 questions (`evaluate.py --answers`): 13 correct, 1 partly correct, 1 wrong ("car lengths" became "carrelli", trolleys, in Italian). In both cases the right article was in the top 5, so the error comes from the LLM, not from the search.

## Limits
- No reranker. BM25 cannot match Italian questions with the English text, except for shared words.
- Small test set: with 36 questions, one question moves recall by about 3 points.
- The LLM is a coding model: its Italian contains wrong words.

The regulations belong to the FIA and are not included in this repository.
