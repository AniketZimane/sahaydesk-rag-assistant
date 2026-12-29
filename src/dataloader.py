
# import re
# import json
# from pathlib import Path

# import pdfplumber

# ROOT_DIR = Path(__file__).resolve().parent.parent
# RAW_DIR = ROOT_DIR / "data" / "raw"
# OUTPUT_FILE = ROOT_DIR / "data" / "processed" / "extracted_documents.json"


# def clean_text(text):
#     """Clean extracted text without removing meaningful content."""

#     if not text:
#         return ""

#     # Normalize line endings
#     text = text.replace("\r\n", "\n").replace("\r", "\n")

#     # Remove null characters
#     text = text.replace("\x00", "")

#     # Remove excessive spaces and tabs
#     text = re.sub(r"[ \t]+", " ", text)

#     # Remove excessive blank lines
#     text = re.sub(r"\n{3,}", "\n\n", text)

#     return text.strip()


# def extract_pdf(file_path):

#     extracted_pages = []

#     with pdfplumber.open(file_path) as pdf:

#         for page_number, page in enumerate(pdf.pages, start=1):

#             # Extract normal page text
#             text = page.extract_text(
#                 layout=False
#             ) or ""

#             # Extract tables separately
#             tables = page.extract_tables() or []

#             table_text = []

#             for table_number, table in enumerate(
#                 tables, start=1
#             ):

#                 rows = []

#                 for row in table:

#                     cleaned_row = [
#                         str(cell).strip() if cell else ""
#                         for cell in row
#                     ]

#                     rows.append(" | ".join(cleaned_row))

#                 if rows:
#                     table_text.append(
#                         f"\n[Table {table_number}]\n"
#                         + "\n".join(rows)
#                     )

#             # Combine page text and extracted tables
#             complete_text = text

#             if table_text:
#                 complete_text += "\n\n" + "\n\n".join(
#                     table_text
#                 )

#             cleaned_text = clean_text(complete_text)

#             if cleaned_text:

#                 extracted_pages.append({
#                     "source": file_path.name,
#                     "page_number": page_number,
#                     "text": cleaned_text
#                 })

#     return extracted_pages


# def extract_txt(file_path):

#     text = file_path.read_text(
#         encoding="utf-8"
#     )

#     cleaned_text = clean_text(text)

#     if not cleaned_text:
#         return []

#     return [{
#         "source": file_path.name,
#         "page_number": None,
#         "text": cleaned_text
#     }]


# def load_all_documents():

#     all_pages = []

#     for file_path in RAW_DIR.iterdir():

#         if file_path.suffix.lower() == ".pdf":

#             print(f"Extracting PDF: {file_path.name}")

#             pages = extract_pdf(file_path)

#         elif file_path.suffix.lower() == ".txt":

#             print(f"Extracting TXT: {file_path.name}")

#             pages = extract_txt(file_path)

#         else:
#             continue

#         all_pages.extend(pages)

#     return all_pages


# def main():

#     OUTPUT_FILE.parent.mkdir(
#         parents=True,
#         exist_ok=True
#     )

#     extracted_data = load_all_documents()

#     if not extracted_data:
#         raise ValueError(
#             "No readable document text found."
#         )

#     with open(
#         OUTPUT_FILE,
#         "w",
#         encoding="utf-8"
#     ) as file:

#         json.dump(
#             extracted_data,
#             file,
#             indent=4,
#             ensure_ascii=False
#         )

#     print("\n========== EXTRACTION SUMMARY ==========")

#     print(f"Total extracted pages/records: {len(extracted_data)}")

#     unique_sources = {
#         item["source"] for item in extracted_data
#     }

#     print(f"Total documents: {len(unique_sources)}")

#     print(f"Output saved to: {OUTPUT_FILE}")

#     for source in sorted(unique_sources):

#         count = sum(
#             1 for item in extracted_data
#             if item["source"] == source
#         )

#         print(f"{source}: {count} pages/records")


# if __name__ == "__main__":
#     main()



import re
import json
from pathlib import Path

import pdfplumber

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
OUTPUT_FILE = ROOT_DIR / "data" / "processed" / "extracted_documents.json"

MAX_PAGES = 20


# --------------------------------
# Text cleaning
# --------------------------------

def clean_text(text):

    if not text:
        return ""

    text = text.replace("\x00", "")

    # Normalize whitespace
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# --------------------------------
# PDF extraction
# --------------------------------

def extract_pdf(file_path):

    extracted_pages = []

    with pdfplumber.open(file_path) as pdf:

        total_pages = len(pdf.pages)

        pages_to_process = min(
            total_pages,
            MAX_PAGES
        )

        print(
            f"\nProcessing: {file_path.name}"
        )

        print(
            f"Total pages: {total_pages} | "
            f"Processing: {pages_to_process}"
        )

        for page_number, page in enumerate(
            pdf.pages[:MAX_PAGES],
            start=1
        ):

            # Extract normal text
            text = page.extract_text() or ""

            # Extract tables
            tables = page.extract_tables() or []

            table_content = []

            for table_number, table in enumerate(
                tables,
                start=1
            ):

                rows = []

                for row in table:

                    cleaned_row = [
                        str(cell).strip() if cell else ""
                        for cell in row
                    ]

                    rows.append(
                        " | ".join(cleaned_row)
                    )

                if rows:

                    table_content.append(
                        f"[Table {table_number}]\n"
                        + "\n".join(rows)
                    )

            # Append extracted tables
            if table_content:

                text += "\n\n"
                text += "\n\n".join(table_content)

            # Clean extracted content
            text = clean_text(text)

            if text:

                extracted_pages.append({
                    "source": file_path.name,
                    "page_number": page_number,
                    "text": text,
                    "table_count": len(tables)
                })

            print(
                f"Page {page_number}/{pages_to_process} completed"
            )

    return extracted_pages


# --------------------------------
# Load all documents
# --------------------------------

def load_all_documents():

    all_pages = []

    if not RAW_DIR.exists():

        raise FileNotFoundError(
            "data/raw directory does not exist"
        )

    for file_path in RAW_DIR.iterdir():

        if file_path.suffix.lower() == ".pdf":

            pages = extract_pdf(file_path)

            all_pages.extend(pages)

        else:

            print(
                f"Skipping unsupported file: {file_path.name}"
            )

    return all_pages


# --------------------------------
# Save extracted content
# --------------------------------

def save_documents(documents):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            documents,
            file,
            indent=4,
            ensure_ascii=False
        )


# --------------------------------
# Main execution
# --------------------------------

def main():

    extracted_documents = load_all_documents()

    if not extracted_documents:

        raise ValueError(
            "No readable text extracted from documents"
        )

    save_documents(extracted_documents)

    unique_sources = {
        item["source"]
        for item in extracted_documents
    }

    total_tables = sum(
        item["table_count"]
        for item in extracted_documents
    )

    print("\n========== EXTRACTION SUMMARY ==========")

    print(f"Documents: {len(unique_sources)}")
    print(f"Extracted pages: {len(extracted_documents)}")
    print(f"Detected tables: {total_tables}")

    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

