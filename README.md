# F1 regulations assistant (minimal RAG)

Personal learning project. Answers questions on the 2026 F1 Sporting Regulations (FIA, Section B, Issue 07, 25 June 2026) and cites the article. Runs fully locally with Ollama.

    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
    mkdir -p docs && curl -fL -A "Mozilla/5.0" -o docs/f1_2026_sporting.pdf "https://api.fia.com/system/files/documents/fia_2026_f1_regulations_-_section_b_sporting_-_iss_07_-_2026-06-25.pdf"
    ollama pull embeddinggemma && ollama pull qwen3.5:4b
    .venv/bin/python ingest.py
    .venv/bin/python ask.py "What is the pit lane speed limit?"

## Web interface

    .venv/bin/uvicorn app:app

Run it from the project folder, then open http://127.0.0.1:8000. The page shows the answer; "Show sources" opens the 5 chunks that the LLM received. Tests: `.venv/bin/python -m pytest`.

| Endpoint | What it does |
|---|---|
| `GET /` | The page (`static/index.html`, no framework) |
| `POST /chat` | `{"question": "..."}` -> answer, chunks, search and LLM times. 422 if the question is empty or over 500 characters, 503 if Ollama fails |
| `GET /health` | 200 if Ollama replies and the index has chunks, otherwise 503 |

FastAPI also writes the API documentation at `/docs`. Every question is independent: there is no chat memory.

## Choices
- **Chunks by article**, long ones split at 1,500 characters with 200 overlap: 388 chunks.
- **Pages 93-99 excluded**: rules for 2027-2029 would mix with 2026.
- **embeddinggemma**: multilingual, indexes everything in about 25 s. bge-m3 gave NaN errors on this GPU and took over 2 minutes.
- **Hybrid search**: Chroma (cosine similarity) finds the meaning, BM25 finds exact words and codes. Reciprocal Rank Fusion joins the two lists by position, because their scores are on different scales.
- **Top 5** chunks go to the LLM. Temperature 0.
- **qwen3.5:4b**, reasoning off: no wrong answers in the test below, against 4 for qwen2.5-coder:7b. It needs a recent Ollama (tested on 0.40.26).

## Evaluation
`evaluate.py` runs the 40 questions in `questions.json`: 36 with an answer in the document, used for retrieval, and 4 without.

| Retrieval | recall@5 | MRR@20 | direct (16) | paraphrased (12) | code (8) |
|---|---|---|---|---|---|
| Vector search | 0.89 (32/36) | 0.82 | 16 | **11** | 5 |
| BM25 | 0.81 (29/36) | 0.71 | 16 | 5 | **8** |
| **Hybrid (in use)** | **0.94 (34/36)** | 0.79 | 16 | 10 | **8** |
| Hybrid candidates + reranker | 0.92 (33/36) | **0.83** | 16 | 10 | 7 |

The last three columns count the questions with the right article in the top 5.
- Vectors miss codes, BM25 misses paraphrases: they fail on different questions.
- Hybrid search has a cost: a chunk found by both searches always beats a chunk found by one (20 candidates per list, RRF k = 60). So a paraphrase that only the vectors understand goes down: question 17 from 2 to 10.
- Both searches fail question 37 ("The lights procedure was called off once"): vectors rank it 16th, BM25 does not find it.

**Reranker: tested, not adopted.** A cross-encoder (`ms-marco-MiniLM-L-6-v2`, on the CPU) reads the question and each candidate together, up to 40 candidates.
- It puts the right article first more often (27 questions against 25), but finds one less in the top 5. The LLM receives 5 chunks, so recall@5 matters more here.
- Search takes about 0.8 s instead of 0.1 s. One question of difference is noise: the reranker is not proven worse, but it does not justify its cost.
- Compared with hybrid search, 10 questions improve and 5 get worse. All 4 questions on document codes improve, all 3 on article numbers ("What does article B5.1.1 say?") get worse: similar articles rank above the right one.
- It is a small model trained on web searches. In question 31 it does not connect "guests" and "badge" with "all persons" and "pass": from 5 to 21.

First test, 15 questions (13 for retrieval): hybrid search improved recall@5 from 0.85 to 1.00. With more questions the value is 0.94, so the first set was too easy.

Answers of the first LLM (qwen2.5-coder:7b), checked by hand on those 15 questions (`evaluate.py --answers`): 13 correct, 1 partly correct, 1 wrong ("car lengths" became "carrelli", trolleys, in Italian). In both cases the right article was in the top 5, so the error comes from the LLM, not from the search.

### Choice of the LLM
`compare_llms.py` gives both models the same 40 questions, chunks and prompt. The answers are in random order without the model name, and were graded before opening the key: 2 correct, 1 partly correct, 0 wrong. If the right article is not in the chunks, "not found" is correct.

| LLM | correct | partly | wrong | points (of 80) | words per answer | seconds per answer |
|---|---|---|---|---|---|---|
| qwen2.5-coder:7b | 33 | 3 | **4** | 69 | 24 | 4.4 |
| **qwen3.5:4b (in use)** | 33 | 7 | **0** | **73** | 47 | 4.1 |

- Same number of correct answers, different errors. qwen2.5-coder invents ("25 points", with a false citation) or says the opposite of the rule (questions 25 and 31). qwen3.5 writes twice as much and gets some details wrong.
- In regulations, "not found" is better than an invented answer with a citation. This is the reason for the choice, more than the 4 points.
- The smaller model is not much faster: on a 4 GB GPU, neither model fits completely.
- Limits of this test: one run; 8 questions graded by me and 32 by an AI assistant (Claude); the style of the answers can reveal the model.

## Limits
- BM25 cannot match Italian questions with the English text, except for shared words.
- Small test set: with 36 questions, one question moves recall by about 3 points.
- The LLM adds details that nobody asked for, and sometimes they are wrong: it expanded "DE" (Demonstration Event) incorrectly. In Italian it can fail: for "Qual è il limite di velocità in pit lane?" it said "not found", with the right article (B1.6.3) first in the chunks. Only this question was tried.

The regulations belong to the FIA and are not included in this repository.
