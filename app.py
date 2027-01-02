"""WEB: the same steps as ask.py, behind an HTTP API, plus one page to use it."""
from pathlib import Path
from time import perf_counter
from typing import Annotated
import ollama
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, StringConstraints
from ask import answer, retrieve
from search import collection

PAGE = Path(__file__).parent / "static" / "index.html"

app = FastAPI(title="F1 regulations assistant")

# FastAPI checks the input against this class and replies 422 if it is not valid.
class ChatRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]

class Chunk(BaseModel):
    article: str
    page: int
    section: str
    score: float
    text: str

class ChatResponse(BaseModel):
    answer: str
    chunks: list[Chunk]
    search_seconds: float
    llm_seconds: float

@app.get("/")
def page():
    return FileResponse(PAGE)

# "def", not "async def": search and LLM block for seconds. FastAPI runs a "def" endpoint in a
# separate thread, so the server can still reply to other requests.
@app.post("/chat")
def chat(request: ChatRequest) -> ChatResponse:
    try:
        start = perf_counter()
        chunks = retrieve(request.question)
        found = perf_counter()
        text = answer(request.question, chunks)
        end = perf_counter()
    except (ConnectionError, ollama.ResponseError) as e:
        raise HTTPException(503, f"Ollama error: {e}")
    return ChatResponse(answer=text, chunks=chunks, search_seconds=found - start, llm_seconds=end - found)

@app.get("/health")
def health(response: Response):
    """Can this server answer now? It needs Ollama and the index."""
    try:
        ollama.list()
        ollama_ok = True
    except Exception:
        ollama_ok = False
    try:
        chunks = collection().count()
    except Exception:
        chunks = 0
    if not (ollama_ok and chunks):
        response.status_code = 503
    return {"ollama": ollama_ok, "chunks": chunks}
