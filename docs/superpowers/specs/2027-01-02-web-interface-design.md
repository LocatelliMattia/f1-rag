# Web interface: short design (approved 2027-01-02)

**Intent.** A local page to ask questions and check the answers. Learning project: every choice must be easy to explain in an interview.

**Approaches**
- FastAPI + one static HTML page: **chosen**. The API stays visible and is reused in Build D.
- Streamlit / Gradio: faster to write, but they hide the API.
- React: too much for one page.

**Design**
- `app.py`: `GET /` (page), `POST /chat` (`{question}` -> answer, chunks, search and LLM times; 422 if empty, 503 if Ollama is off), `GET /health` (Ollama and index).
- `static/index.html`: HTML and JavaScript, no framework. Shows "Searching..." while waiting.
- Retrieved chunks are **hidden by default**; a button shows or hides them.
- `ask.py` does not change. Few endpoint tests, with a fake LLM.
- Dependencies: fastapi, uvicorn; pytest for the tests.

**Not included.** Chat memory, streaming, login, network access (127.0.0.1 only).
