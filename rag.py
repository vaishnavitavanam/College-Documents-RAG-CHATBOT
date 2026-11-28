
import re
from pathlib import Path
from pypdf import PdfReader

# Configuration
DOCS_DIR = Path("docs")
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50


# ---------------- PDF TEXT EXTRACTION ----------------

def load_pdf(path):
    """Extract text page by page from a PDF."""

    reader = PdfReader(str(path))

    for i, page in enumerate(reader.pages, start=1):

        text = (page.extract_text() or "").strip()

        if text:
            yield i, text


# ---------------- DOCUMENT PREPROCESSING ----------------

def clean_text(text):
    """Clean and normalize extracted text."""

    # Remove unwanted control characters
    text = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", text)

    # Normalize multiple spaces and line breaks
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def create_chunks(text):
    """Divide text into overlapping word-based chunks."""

    words = text.split()
    chunks = []

    step = CHUNK_SIZE - CHUNK_OVERLAP

    for start in range(0, len(words), step):

        chunk = words[start:start + CHUNK_SIZE]

        if chunk:
            chunks.append(" ".join(chunk))

    return chunks


# ---------------- DOCUMENT LOADING ----------------

def load_documents():

    pdfs = sorted(DOCS_DIR.glob("*.pdf"))

    if not pdfs:
        raise SystemExit(
            f"No PDFs found in {DOCS_DIR}/. Add some first."
        )

    total_chunks = 0

    for pdf in pdfs:

        for page_no, extracted_text in load_pdf(pdf):

            # Step 1: Clean extracted text
            cleaned_text = clean_text(extracted_text)

            # Step 2: Create overlapping chunks
            chunks = create_chunks(cleaned_text)

            print(f"Document: {pdf.name}")
            print(f"Page: {page_no}")
            print(f"Extracted text: {cleaned_text[:200]}")

            print(f"Number of chunks: {len(chunks)}")

            for i, chunk in enumerate(chunks, start=1):

                print(f"\nChunk {i}:")
                print(chunk)

            total_chunks += len(chunks)

            print("-" * 50)

    print(f"\nTotal chunks created: {total_chunks}")


if __name__ == "__main__":
    load_documents()
