import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parent.parent
CHUNKS_DIR = ROOT_DIR / "data" / "chunks"
CHROMA_DIR = ROOT_DIR / "data" / "chroma"

MODEL_NAME = "all-MiniLM-L6-v2"


def embed_chunks(label):
    chunk_file = CHUNKS_DIR / f"chunks_{label}.json"
    with open(chunk_file, encoding="utf-8") as f:
        chunks = json.load(f)

    model = SentenceTransformer(MODEL_NAME)
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(f"docs_{label}")

    collection.add(
        ids=[c["chunk_id"] for c in chunks],
        embeddings=embeddings.tolist(),
        documents=texts,
        metadatas=[
            {"source": c["source"], "page_number": c["page_number"]}
            for c in chunks
        ],
    )
    print(f"[{label}] Stored {len(chunks)} chunks in collection 'docs_{label}'")


def main():
    for label in ("small", "large"):
        embed_chunks(label)


if __name__ == "__main__":
    main()
