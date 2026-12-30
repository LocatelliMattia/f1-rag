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
- **Chroma**, cosine similarity, top 5. Temperature 0.

## Evaluation
`evaluate.py` runs the questions in `questions.json`: 13 with an answer in the document, used for retrieval, and 2 without.

| Retrieval | recall@5 | recall@10 | MRR@20 |
|---|---|---|---|
| Vector search (baseline) | 0.85 (11/13) | 1.00 (13/13) | 0.81 |

Both misses at 5 are questions about a document code (ranks 6 and 10).

## Limits
- Vector search only: no keywords, no reranker.
- Small test set: with 13 questions, one question moves recall by about 8 points.
- The LLM is a coding model: its Italian contains wrong words.
- Codes that appear only inside the text can be missed: the only chunk with `FIA-F1-DOC-079` is ranked 10th.

The regulations belong to the FIA and are not included in this repository.
