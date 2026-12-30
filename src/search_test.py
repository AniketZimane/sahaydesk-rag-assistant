from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = ROOT_DIR / "data" / "chroma"
MODEL_NAME = "all-MiniLM-L6-v2"

QUESTIONS = [
    "What are the latest trends in AI research?",
    "How is AI being used in healthcare?",
    "What is the state of large language models?",
    "How does AI impact the job market?",
    "What are the key AI safety concerns?",
]


def search(collection, model, query, n=2):
    embedding = model.encode([query])[0].tolist()
    results = collection.query(query_embeddings=[embedding], n_results=n)
    return results["documents"][0], results["metadatas"][0]


def main():
    model = SentenceTransformer(MODEL_NAME)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    for label in ("small", "large"):
        collection = client.get_collection(f"docs_{label}")
        print(f"\n{'='*60}")
        print(f"CHUNK SIZE: {label.upper()}")
        print(f"{'='*60}")

        for question in QUESTIONS:
            docs, metas = search(collection, model, question)
            print(f"\nQ: {question}")
            for i, (doc, meta) in enumerate(zip(docs, metas), 1):
                print(f"  [{i}] {meta['source']} p{meta['page_number']}: {doc[:120]}...")


if __name__ == "__main__":
    main()
