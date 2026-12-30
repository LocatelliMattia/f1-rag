"""Shared by ingest.py and search.py: documents and questions MUST use the same embedding model."""
import ollama

EMBED_MODEL = "embeddinggemma"  # multilingual: Italian question, English document
COLLECTION = "f1_sporting"

# This model was trained with a different prefix for documents and for questions.
def embed_documents(chunks):
    return ollama.embed(model=EMBED_MODEL, input=[
        f"title: {c['article']} - {c['section']} | text: {c['text']}" for c in chunks]).embeddings

def embed_question(question):
    return ollama.embed(model=EMBED_MODEL, input=f"task: search result | query: {question}").embeddings[0]
