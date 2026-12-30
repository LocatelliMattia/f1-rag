"""OFFLINE: PDF -> clean text -> chunks by article -> embeddings -> Chroma."""
import re
import chromadb, pymupdf
from common import COLLECTION, embed_documents

PDF = "docs/f1_2026_sporting.pdf"
MAX_CHARS = 1500            # about 350 tokens
OVERLAP = 200
LAST_PAGE = 92              # from page 93: rules for 2027-2029, they would mix with 2026

# Page header. Two layouts exist (pages 90-92 differ), so match from its first to its last words.
HEADER = re.compile(r"SECTION B: SPORTING.{0,250}?Issue 07\s*(?:0\s+B\s*)?", re.S)
# "B1.6" (section), "B1.6.3" (article) or "APPENDIX B2: ..." alone at the start of a line
HEADING = re.compile(r"^(B\d+\.\d+(?:\.\d+)?|APPENDIX B\d+:[^\n]*)\s*$", re.M)

def load_text():
    """Whole text + the position where each page starts (needed to cite the page)."""
    text, starts = "", []
    for i, page in enumerate(pymupdf.open(PDF), start=1):
        if 4 <= i <= LAST_PAGE:                  # pages 1-3 are the table of contents
            starts.append((len(text), i))
            text += HEADER.sub("", page.get_text()) + "\n"
    return text, starts

def split_long(body):
    """Short article = one chunk. Long article = pieces with overlap, cut at a line end."""
    pieces, start = [], 0
    while start < len(body):
        end = min(start + MAX_CHARS, len(body))
        if end < len(body):
            cut = body.rfind("\n", start + MAX_CHARS // 2, end)
            end = cut if cut > 0 else end
        pieces.append((start, body[start:end].strip()))
        if end == len(body):
            break
        start = end - OVERLAP
        while not body[start - 1].isspace():     # do not start in the middle of a word
            start += 1
    return pieces

def make_chunks():
    text, starts = load_text()
    heads = list(HEADING.finditer(text))
    chunks, section = [], ""
    for h, nxt in zip(heads, heads[1:] + [None]):
        article = h.group(1).split(":")[0]
        body = text[h.end(): nxt.start() if nxt else len(text)]
        if article.count(".") == 1:              # section: keep its title for its articles
            section = body.strip().split("\n")[0]
        elif article.startswith("APPENDIX"):
            section = h.group(1).split(":")[1].strip()
        for offset, piece in split_long(body):
            # A section title with no text is not useful. A short article is: it is a real rule.
            if len(piece) < 60 and article.count(".") != 2:
                continue
            page = [p for pos, p in starts if pos <= h.end() + offset][-1]
            chunks.append({"article": article, "section": section, "page": page,
                           # the title inside the text gives context to the embedding
                           "text": f"{article} - {section}\n{piece}"})
    return chunks

if __name__ == "__main__":
    chunks = make_chunks()
    client = chromadb.PersistentClient("db")
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)           # rebuild from zero: no duplicates
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    for i in range(0, len(chunks), 32):
        batch = chunks[i:i + 32]
        vectors = embed_documents(batch)
        col.add(ids=[str(i + j) for j in range(len(batch))],
                embeddings=vectors,
                documents=[c["text"] for c in batch],
                metadatas=[{k: c[k] for k in ("article", "section", "page")} for c in batch])
        print(f"{min(i + 32, len(chunks))}/{len(chunks)}", flush=True)
