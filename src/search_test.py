from rag import ask

QUESTIONS = [
    "When was the AI Index Report published?",
    "How has AI investment changed over recent years?",
    "What is the state of large language models?",
    "How does AI impact the job market?",
    "What are the key AI safety concerns?",
    "How is AI being used in healthcare?",
    "What countries are leading in AI development?",
    "What is the role of AI in education?",
    "How is AI affecting scientific research?",
    "What are the main challenges in AI regulation?",
]


def main():
    print("=" * 70)
    print("RAG CITATION VERIFICATION — 10 QUESTIONS")
    print("=" * 70)

    for i, question in enumerate(QUESTIONS, 1):
        print(f"\n[{i:02d}] Q: {question}")
        print("-" * 60)
        answer, citations, chunks = ask(question)
        print(f"A: {answer}")
        print(f"\nCitations:\n{citations}")
        print(f"\nChunks used: {len(chunks)} | "
              f"Sources: {', '.join(set(c['source'] for c in chunks))}")
        print("=" * 70)


if __name__ == "__main__":
    main()
