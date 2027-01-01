from pathlib import Path

import chromadb
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = ROOT_DIR / "data" / "chroma"
MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-120b"
TOP_K = 3

_embedder = None
_client = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(MODEL_NAME)
    return _embedder


def get_chroma():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _client


def retrieve(query, collection_label="small", n=TOP_K):
    model = get_embedder()
    embedding = model.encode([query])[0].tolist()
    collection = get_chroma().get_collection(f"docs_{collection_label}")
    results = collection.query(query_embeddings=[embedding], n_results=n)
    chunks = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        chunks.append({
            "text": doc,
            "source": meta["source"],
            "page": meta["page_number"],
        })
    return chunks


def format_context(chunks):
    parts = []
    for i, c in enumerate(chunks, 1):
        parts.append(f"[{i}] (Source: {c['source']}, Page {c['page']})\n{c['text']}")
    return "\n\n".join(parts)


def format_citations(chunks):
    seen = set()
    lines = []
    for i, c in enumerate(chunks, 1):
        key = (c["source"], c["page"])
        if key not in seen:
            seen.add(key)
            lines.append(f"  [{i}] {c['source']}, Page {c['page']}")
    return "\n".join(lines)


def ask(question, collection_label="small"):
    chunks = retrieve(question, collection_label)
    context = format_context(chunks)

    prompt = f"""Answer the question using only the context below.
After your answer, you MUST list the sources you used.

Context:
{context}

Question: {question}
"""
    groq = Groq()
    response = groq.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = response.choices[0].message.content.strip()
    citations = format_citations(chunks)
    return answer, citations, chunks


if __name__ == "__main__":
    q = "What are the latest trends in AI research?"
    answer, citations, _ = ask(q)
    print(f"Q: {q}\n")
    print(f"A: {answer}\n")
    print(f"Citations:\n{citations}")
