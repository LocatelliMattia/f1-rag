"""Endpoint tests. Search and LLM are fake: the tests are fast and do not need Ollama."""
import ollama
import pytest
from fastapi.testclient import TestClient
import app

CHUNK = {"id": "1", "text": "80 km/h", "score": 0.03, "article": "B1.6.3", "page": 12, "section": "Pit lane"}

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app, "retrieve", lambda question: [CHUNK])
    monkeypatch.setattr(app, "answer", lambda question, chunks: f"{question} -> 80 km/h [B1.6.3]")
    return TestClient(app.app)

def fail(error):
    def f(*args):
        raise error
    return f

def test_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]

def test_chat(client):
    r = client.post("/chat", json={"question": "  Speed limit?  "})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Speed limit? -> 80 km/h [B1.6.3]"      # spaces removed
    assert body["chunks"] == [{k: v for k, v in CHUNK.items() if k != "id"}]
    assert body["search_seconds"] >= 0 and body["llm_seconds"] >= 0

@pytest.mark.parametrize("question", ["", "   ", "x" * 501])
def test_chat_rejects_bad_question(client, question):
    assert client.post("/chat", json={"question": question}).status_code == 422

@pytest.mark.parametrize("step", ["retrieve", "answer"])
@pytest.mark.parametrize("error", [ConnectionError("off"), ollama.ResponseError("model not found")])
def test_chat_ollama_error(client, monkeypatch, step, error):
    monkeypatch.setattr(app, step, fail(error))
    r = client.post("/chat", json={"question": "Speed limit?"})
    assert r.status_code == 503
    assert "Ollama" in r.json()["detail"]

def test_health(client, monkeypatch):
    monkeypatch.setattr(app, "collection", lambda: type("C", (), {"count": lambda self: 388})())
    monkeypatch.setattr(app.ollama, "list", lambda: None)
    r = client.get("/health")
    assert (r.status_code, r.json()) == (200, {"ollama": True, "chunks": 388})

def test_health_when_everything_is_down(client, monkeypatch):
    monkeypatch.setattr(app, "collection", fail(ValueError("no collection")))
    monkeypatch.setattr(app.ollama, "list", fail(ConnectionError("off")))
    r = client.get("/health")
    assert (r.status_code, r.json()) == (503, {"ollama": False, "chunks": 0})
