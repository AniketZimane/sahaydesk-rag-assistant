import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = ROOT_DIR / "data" / "processed" / "extracted_documents.json"
OUTPUT_DIR = ROOT_DIR / "data" / "chunks"

CHUNK_CONFIGS = [
    {"size": 300, "overlap": 50,  "label": "small"},
    {"size": 700, "overlap": 150, "label": "large"},
]


def split_into_chunks(text, chunk_size, overlap):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap
    return chunks


def chunk_documents(pages, chunk_size, overlap):
    chunks = []
    for page in pages:
        for i, chunk_text in enumerate(
            split_into_chunks(page["text"], chunk_size, overlap)
        ):
            chunks.append({
                "chunk_id": f"{page['source']}_p{page['page_number']}_c{i}",
                "source": page["source"],
                "page_number": page["page_number"],
                "text": chunk_text,
            })
    return chunks


def main():
    with open(INPUT_FILE, encoding="utf-8") as f:
        pages = json.load(f)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for config in CHUNK_CONFIGS:
        chunks = chunk_documents(pages, config["size"], config["overlap"])
        out_file = OUTPUT_DIR / f"chunks_{config['label']}.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)
        print(f"[{config['label']}] size={config['size']} overlap={config['overlap']} → {len(chunks)} chunks → {out_file.name}")


if __name__ == "__main__":
    main()
