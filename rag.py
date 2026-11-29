
import re
from pathlib import Path
from collections import defaultdict

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi


# ---------------- CONFIGURATION ----------------

DOCS_DIR = Path("docs")
DB_DIR = "chroma_db"
COLLECTION_NAME = "college_docs"

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
BATCH_SIZE = 32

TOP_K = 5
RRF_K = 60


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


# ---------------- TEXT TOKENIZATION ----------------

def tokenize(text):
    """Convert text into lowercase word tokens."""

    return re.findall(r"\b\w+\b", text.lower())


# ---------------- EMBEDDING GENERATION ----------------

def generate_embeddings(model, chunks):
    """Generate normalized vector embeddings."""

    return model.encode(
        chunks,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )


# ---------------- CHROMADB INITIALIZATION ----------------

def initialize_database():
    """Initialize persistent ChromaDB collection."""

    client = chromadb.PersistentClient(path=DB_DIR)

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    return client, collection


# ---------------- BM25 INITIALIZATION ----------------

def initialize_bm25(chunks):
    """Build BM25 index from document chunks."""

    tokenized_chunks = [
        tokenize(chunk) for chunk in chunks
    ]

    return BM25Okapi(tokenized_chunks)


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

                chunk_id = (
                    f"{pdf.stem}_page_{page_no}_chunk_{chunk_no}"
                )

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

    print("\nGenerating embeddings...")

    embeddings = generate_embeddings(model, all_chunks)

    print(f"Embedding shape: {embeddings.shape}")

    # Replace existing records
    existing_ids = collection.get(include=[])["ids"]

    if existing_ids:
        collection.delete(ids=existing_ids)

    collection.add(
        ids=all_ids,
        documents=all_chunks,
        embeddings=embeddings.tolist(),
        metadatas=all_metadata
    )

    bm25 = initialize_bm25(all_chunks)

    print("\nChromaDB indexing completed!")
    print("BM25 indexing completed!")
    print(f"Stored records: {collection.count()}")

    return bm25, all_chunks, all_metadata


# ---------------- VECTOR SEARCH ----------------

def vector_search(model, collection, query, top_k=TOP_K):

    if collection.count() == 0:
        return []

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

    retrieved = []

    for i, document in enumerate(results["documents"][0]):

        retrieved.append({
            "id": results["ids"][0][i],
            "document": document,
            "metadata": results["metadatas"][0][i],
            "score": results["distances"][0][i]
        })

    return retrieved


# ---------------- BM25 SEARCH ----------------

def bm25_search(bm25, chunks, metadata, query, top_k=TOP_K):

    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    retrieved = []

    for index in ranked_indices:

        if scores[index] <= 0:
            break

        retrieved.append({
            "id": f"{metadata[index]['source']}_"
                  f"page_{metadata[index]['page']}_"
                  f"chunk_{metadata[index]['chunk']}",
            "document": chunks[index],
            "metadata": metadata[index],
            "score": float(scores[index])
        })

        if len(retrieved) == top_k:
            break

    return retrieved


# ---------------- RECIPROCAL RANK FUSION ----------------

def reciprocal_rank_fusion(vector_results, bm25_results, top_k=TOP_K):
    """Combine ranked results using Reciprocal Rank Fusion."""

    fused_scores = defaultdict(float)
    documents = {}

    result_lists = [
        vector_results,
        bm25_results
    ]

    for results in result_lists:

        for rank, result in enumerate(results, start=1):

            doc_id = result["id"]

            fused_scores[doc_id] += (
                1 / (RRF_K + rank)
            )

            documents[doc_id] = result

    ranked_ids = sorted(
        fused_scores,
        key=lambda doc_id: fused_scores[doc_id],
        reverse=True
    )

    fused_results = []

    for doc_id in ranked_ids[:top_k]:

        result = documents[doc_id].copy()

        result["rrf_score"] = fused_scores[doc_id]

        fused_results.append(result)

    return fused_results


# ---------------- RESULT DISPLAY ----------------

def display_results(results, method):

    print(f"\n{method} Retrieval Results:")

    if not results:
        print("No matching documents found.")
        return

    for rank, result in enumerate(results, start=1):

        metadata = result["metadata"]

        score = result.get(
            "rrf_score",
            result["score"]
        )

        print(f"\nResult {rank}")
        print(f"Source: {metadata['source']}")
        print(f"Page: {metadata['page']}")
        print(f"Score: {score:.6f}")
        print(f"Content: {result['document'][:300]}")


# ---------------- MAIN ----------------

if __name__ == "__main__":

    print("Loading embedding model...")

    model = SentenceTransformer(EMBED_MODEL)

    client, collection = initialize_database()

    bm25, chunks, metadata = ingest_documents(
        model, collection
    )

    while True:

        query = input(
            "\nEnter your question (or 'exit'): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        # Vector retrieval
        vector_results = vector_search(
            model, collection, query
        )

        # BM25 retrieval
        keyword_results = bm25_search(
            bm25, chunks, metadata, query
        )

        # Hybrid retrieval
        hybrid_results = reciprocal_rank_fusion(
            vector_results,
            keyword_results
        )

        display_results(vector_results, "Vector")
        display_results(keyword_results, "BM25")
        display_results(hybrid_results, "Hybrid RRF")
