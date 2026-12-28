
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

# -----------------------------------
# 1. Load environment variables
# -----------------------------------

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
model_name = os.getenv("GROQ_MODEL")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing in .env")

if not model_name:
    raise ValueError("GROQ_MODEL is missing in .env")

client = Groq(api_key=api_key)

# -----------------------------------
# 2. Load documents
# -----------------------------------

DATA_DIR = Path("data")


def load_documents():
    documents = []

    for file_path in DATA_DIR.iterdir():

        if file_path.suffix.lower() == ".txt":
            text = file_path.read_text(encoding="utf-8")

        elif file_path.suffix.lower() == ".pdf":
            reader = PdfReader(str(file_path))
            text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

        else:
            continue

        if text.strip():
            documents.append({
                "source": file_path.name,
                "text": text
            })

    return documents


# -----------------------------------
# 3. Split documents into chunks
# -----------------------------------

def create_chunks(documents, chunk_size=1000, overlap=200):

    chunks = []

    for document in documents:

        text = document["text"]
        start = 0

        while start < len(text):

            end = start + chunk_size
            chunk_text = text[start:end]

            if chunk_text.strip():
                chunks.append({
                    "source": document["source"],
                    "text": chunk_text
                })

            start += chunk_size - overlap

    return chunks


# -----------------------------------
# 4. Generate embeddings
# -----------------------------------

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


def generate_embeddings(chunks):

    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings


# -----------------------------------
# 5. Retrieve top relevant chunks
# -----------------------------------

def retrieve_chunks(question, chunks, embeddings, top_k=4):

    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )[0]

    # Cosine similarity because vectors are normalized
    scores = embeddings @ query_embedding

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append({
            "source": chunks[index]["source"],
            "text": chunks[index]["text"],
            "score": float(scores[index])
        })

    return results


# -----------------------------------
# 6. Build prompt and call Groq
# -----------------------------------

def generate_answer(question, retrieved_chunks):

    context = "\n\n".join(
        f"Source: {chunk['source']}\n"
        f"Content: {chunk['text']}"
        for chunk in retrieved_chunks
    )

    prompt = f"""
You are a helpful document question-answering assistant.

Answer the user's question using ONLY the provided context.

If the answer is not available in the context,
clearly say that the information was not found
in the provided documents.

CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content


# -----------------------------------
# 7. Main execution
# -----------------------------------

def main():

    documents = load_documents()

    if not documents:
        raise ValueError(
            "No PDF or TXT documents found inside data/"
        )

    print(f"Loaded {len(documents)} documents")

    chunks = create_chunks(documents)

    if not chunks:
        raise ValueError("No text chunks were generated")

    print(f"Created {len(chunks)} chunks")

    embeddings = generate_embeddings(chunks)

    print("Embeddings generated successfully!")

    question = input("\nAsk a question about your documents: ")

    if not question.strip():
        print("Please enter a question.")
        return

    retrieved_chunks = retrieve_chunks(
        question,
        chunks,
        embeddings,
        top_k=4
    )

    # Display retrieved chunks
    print("\n========== RETRIEVED CHUNKS ==========")

    for i, chunk in enumerate(retrieved_chunks, start=1):

        print(f"\nChunk {i}")
        print(f"Source: {chunk['source']}")
        print(f"Similarity: {chunk['score']:.4f}")
        print(f"Content:\n{chunk['text']}")

    # Generate final answer
    answer = generate_answer(
        question,
        retrieved_chunks
    )

    print("\n========== FINAL ANSWER ==========")
    print(answer)


if __name__ == "__main__":
    main()
