
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# ----------------------------------
# 1. Configuration
# ----------------------------------

INPUT_FILE = Path("data/processed/extracted_documents.json")
CHUNKS_FILE = Path("data/processed/chunks.json")
CHROMA_PATH = "chroma_db"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CONFIGURATIONS = [
    {
        "name": "500",
        "chunk_size": 500,
        "chunk_overlap": 100
    },
    {
        "name": "1000",
        "chunk_size": 1000,
        "chunk_overlap": 200
    }
]


# ----------------------------------
# 2. Load extracted documents
# ----------------------------------

def load_documents():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


# ----------------------------------
# 3. Split text into overlapping chunks
# ----------------------------------

def create_chunks(documents, chunk_size, chunk_overlap):

    if chunk_overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size")

    all_chunks = []
    step = chunk_size - chunk_overlap

    for document in documents:

        text = document["text"]
        source = document["source"]
        page_number = document["page_number"]

        start = 0
        chunk_index = 0

        while start < len(text):

            end = start + chunk_size
            chunk_text = text[start:end].strip()

            if chunk_text:
                all_chunks.append({
                    "chunk_id": (
                        f"{source}_page_{page_number}_"
                        f"chunk_{chunk_index}"
                    ),
                    "source": source,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                    "text": chunk_text
                })

            start += step
            chunk_index += 1

    return all_chunks


# ----------------------------------
# 4. Generate embeddings
# ----------------------------------

def generate_embeddings(model, chunks):

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return embeddings


# ----------------------------------
# 5. Store in ChromaDB
# ----------------------------------

def store_in_chroma(collection, chunks, embeddings):

    ids = [chunk["chunk_id"] for chunk in chunks]

    documents = [chunk["text"] for chunk in chunks]

    metadatas = [
        {
            "source": chunk["source"],
            "page_number": chunk["page_number"],
            "chunk_index": chunk["chunk_index"]
        }
        for chunk in chunks
    ]

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    print(f"Stored {len(chunks)} chunks in ChromaDB.")


# ----------------------------------
# 6. Semantic search
# ----------------------------------

def search_documents(collection, model, question, top_k=3):

    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )[0]

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k
    )

    print("\n" + "=" * 70)
    print(f"QUESTION: {question}")
    print("=" * 70)

    for index in range(len(results["ids"][0])):

        print(f"\nResult {index + 1}")

        print("Chunk ID:", results["ids"][0][index])

        print(
            "Source:",
            results["metadatas"][0][index]["source"]
        )

        print(
            "Page:",
            results["metadatas"][0][index]["page_number"]
        )

        print(
            "Distance:",
            round(results["distances"][0][index], 4)
        )

        print("Text:")
        print(results["documents"][0][index])


# ----------------------------------
# 7. Main execution
# ----------------------------------

def main():

    print("Loading extracted documents...")

    documents = load_documents()

    print("Total extracted pages:", len(documents))

    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    client = chromadb.PersistentClient(
        path=CHROMA_PATH
    )

    all_chunks_for_json = []

    questions = [
        "What is artificial intelligence?",
        "How does the transformer architecture work?",
        "What is the purpose of attention mechanisms?",
        "What is generative AI and what are its risks?",
        "How is machine learning used for prediction?"
    ]

    for config in CONFIGURATIONS:

        print("\n" + "#" * 70)
        print("EXPERIMENT:", config["name"])
        print("#" * 70)

        chunks = create_chunks(
            documents,
            config["chunk_size"],
            config["chunk_overlap"]
        )

        print("Generated chunks:", len(chunks))

        # Keep the experiment configuration with each chunk
        for chunk in chunks:
            chunk["experiment"] = config["name"]

        all_chunks_for_json.extend(chunks)

        embeddings = generate_embeddings(model, chunks)

        print("Embedding shape:", embeddings.shape)

        collection = client.get_or_create_collection(
            name=f"ai_documents_{config['name']}",
            metadata={"hnsw:space": "cosine"}
        )

        store_in_chroma(
            collection,
            chunks,
            embeddings
        )

        # Search using five sample questions
        for question in questions:

            search_documents(
                collection,
                model,
                question,
                top_k=3
            )

    # Save chunks for inspection
    CHUNKS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(CHUNKS_FILE, "w", encoding="utf-8") as file:
        json.dump(
            all_chunks_for_json,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nProcessing completed successfully!")


if __name__ == "__main__":
    main()
