
import re
from pathlib import Path

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# ---------------- CONFIGURATION ----------------

DOCS_DIR = Path("docs")
DB_DIR = "chroma_db"
COLLECTION_NAME = "college_docs"

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
BATCH_SIZE = 32


# ---------------- PDF TEXT EXTRACTION ----------------

def load_pdf(path):
    """Extract text page by page from a PDF."""

    reader = PdfReader(str(path))

    for page_no, page in enumerate(reader.pages, start=1):

        text = (page.extract_text() or "").strip()

        if text:
            yield page_no, text


# ---------------- DOCUMENT PREPROCESSING ----------------

def clean_text(text):
    """Clean and normalize extracted text."""

    text = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def create_chunks(text):
    """Create overlapping word-based chunks."""

    words = text.split()
    chunks = []

    step = CHUNK_SIZE - CHUNK_OVERLAP

    for start in range(0, len(words), step):

        chunk = words[start:start + CHUNK_SIZE]

        if chunk:
            chunks.append(" ".join(chunk))

    return chunks


# ---------------- EMBEDDING GENERATION ----------------

def generate_embeddings(model, chunks):
    """Generate normalized vector embeddings."""

    embeddings = model.encode(
        chunks,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings


# ---------------- CHROMADB INITIALIZATION ----------------

def initialize_database():
    """Create a persistent ChromaDB client and collection."""

    client = chromadb.PersistentClient(path=DB_DIR)

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    return client, collection


# ---------------- DOCUMENT INGESTION ----------------

def ingest_documents(model, collection):

    pdfs = sorted(DOCS_DIR.glob("*.pdf"))

    if not pdfs:
        raise SystemExit(f"No PDFs found in {DOCS_DIR}/")

    all_chunks = []
    all_ids = []
    all_metadata = []

    for pdf in pdfs:

        for page_no, extracted_text in load_pdf(pdf):

            cleaned_text = clean_text(extracted_text)
            chunks = create_chunks(cleaned_text)

            for chunk_no, chunk in enumerate(chunks, start=1):

                chunk_id = f"{pdf.stem}_page_{page_no}_chunk_{chunk_no}"

                all_chunks.append(chunk)
                all_ids.append(chunk_id)

                all_metadata.append({
                    "source": pdf.name,
                    "page": page_no,
                    "chunk": chunk_no
                })

    if not all_chunks:
        raise SystemExit("No readable PDF text found.")

    print(f"\nTotal chunks: {len(all_chunks)}")

    # Generate embeddings
    print("\nGenerating embeddings...")

    embeddings = generate_embeddings(model, all_chunks)

    print(f"Embedding shape: {embeddings.shape}")

    # Replace existing indexed records with current documents
    existing_ids = collection.get(include=[])["ids"]

    if existing_ids:
        collection.delete(ids=existing_ids)

    # Store embeddings and document information
    collection.add(
        ids=all_ids,
        documents=all_chunks,
        embeddings=embeddings.tolist(),
        metadatas=all_metadata
    )

    print("\nDocuments successfully stored in ChromaDB!")
    print(f"Stored records: {collection.count()}")


# ---------------- VECTOR SEARCH ----------------

def search_documents(model, collection, query, top_k=5):
    """Retrieve the most similar document chunks."""

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    print("\nRetrieved Documents:")

    for i, document in enumerate(results["documents"][0]):

        metadata = results["metadatas"][0][i]
        distance = results["distances"][0][i]

        print(f"\nResult {i + 1}")
        print(f"Source: {metadata['source']}")
        print(f"Page: {metadata['page']}")
        print(f"Distance: {distance:.4f}")
        print(f"Content: {document[:300]}")


# ---------------- MAIN ----------------

if __name__ == "__main__":

    print("Loading embedding model...")

    model = SentenceTransformer(EMBED_MODEL)

    client, collection = initialize_database()

    ingest_documents(model, collection)

    while True:

        query = input("\nEnter your question (or 'exit'): ").strip()

        if query.lower() == "exit":
            break

        if query:
            search_documents(model, collection, query)
