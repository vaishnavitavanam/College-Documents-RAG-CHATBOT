
import re
from pathlib import Path

import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# ---------------- CONFIGURATION ----------------

DOCS_DIR = Path("docs")

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50

EMBED_MODEL = "BAAI/bge-small-en-v1.5"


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

    text = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", text)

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


# ---------------- EMBEDDING GENERATION ----------------

def generate_embeddings(chunks):
    """Generate vector embeddings for document chunks."""

    model = SentenceTransformer(EMBED_MODEL)

    embeddings = model.encode(
        chunks,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings


# ---------------- DOCUMENT LOADING ----------------

def load_documents():

    pdfs = sorted(DOCS_DIR.glob("*.pdf"))

    if not pdfs:
        raise SystemExit(
            f"No PDFs found in {DOCS_DIR}/. Add some first."
        )

    all_chunks = []
    total_chunks = 0

    for pdf in pdfs:

        for page_no, extracted_text in load_pdf(pdf):

            cleaned_text = clean_text(extracted_text)

            chunks = create_chunks(cleaned_text)

            print(f"\nDocument: {pdf.name}")
            print(f"Page: {page_no}")
            print(f"Number of chunks: {len(chunks)}")

            for i, chunk in enumerate(chunks, start=1):

                print(f"\nChunk {i}:")
                print(chunk)

                all_chunks.append(chunk)

            total_chunks += len(chunks)

            print("-" * 50)

    print(f"\nTotal chunks created: {total_chunks}")

    # Generate embeddings for all document chunks
    print("\nGenerating document embeddings...")

    embeddings = generate_embeddings(all_chunks)

    print("\nEmbedding generation completed!")

    print(f"Total embeddings: {len(embeddings)}")
    print(f"Embedding dimensions: {embeddings.shape[1]}")
    print(f"Embedding matrix shape: {embeddings.shape}")

    return all_chunks, embeddings


# ---------------- MAIN ----------------

if __name__ == "__main__":

    chunks, embeddings = load_documents()
