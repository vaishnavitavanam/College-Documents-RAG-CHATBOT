"""
College-documents RAG chatbot: core pipeline.

CLI usage:
    python rag.py ingest                      # build the index from docs/*.pdf
    python rag.py ask "attendance for exams?" # ask one question
"""
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

# ---------------- Config ----------------
DOCS_DIR = Path("docs")
DB_DIR = "chroma_db"
COLLECTION = "college_docs"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CHUNK_WORDS = 300      # roughly 400 tokens
OVERLAP_WORDS = 50
TOP_K = 6
MIN_SCORE = 0.35       # below this, the bot says "I don't know"

PROVIDER = os.getenv("LLM_PROVIDER", "anthropic")        # "anthropic" or "ollama"
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

SYSTEM = (
    "Answer the question in one or two short sentences using ONLY the "
    "context passages. Give the answer directly. Do not describe the "
    "passages, do not mention headings, and do not explain what is missing. "
    "If the answer is not in the context, reply exactly: "
    "I couldn't find this in the college documents."
)


# ---------------- Helpers ----------------
def _tok(text):
    return re.findall(r"\w+", text.lower())


def load_pdf(path):
    """Yield (page_number, text) for each non-empty page."""
    reader = PdfReader(str(path))
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            yield i, re.sub(r"\s+", " ", text)


def chunk_words(text, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    words = text.split()
    if len(words) <= size:
        return [text]
    step = size - overlap
    return [" ".join(words[s:s + size]) for s in range(0, len(words), step)
            if words[s:s + size]]


def confidence_label(score):
    if score >= 0.60:
        return "High"
    if score >= 0.40:
        return "Medium"
    return "Low"


# ---------------- Main class ----------------
class RAG:
    def __init__(self):
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.client = chromadb.PersistentClient(path=DB_DIR)
        self.col = self.client.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"})
        self._load_bm25()

    def _load_bm25(self):
        data = self.col.get(include=["documents"])
        self.ids = data["ids"]
        self.docs = data["documents"]
        self.bm25 = (BM25Okapi([_tok(d) for d in self.docs])
                     if self.docs else None)

    # ---- Ingestion ----
    def ingest(self):
        pdfs = sorted(DOCS_DIR.glob("*.pdf"))
        if not pdfs:
            raise SystemExit(f"No PDFs found in {DOCS_DIR}/. Add some first.")
        try:
            self.client.delete_collection(COLLECTION)
        except Exception:
            pass
        self.col = self.client.create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"})

        ids, texts, metas = [], [], []
        for pdf in pdfs:
            for page_no, text in load_pdf(pdf):
                for i, chunk in enumerate(chunk_words(text)):
                    ids.append(f"{pdf.name}-p{page_no}-c{i}")
                    texts.append(chunk)
                    metas.append({"source": pdf.name, "page": page_no})

        embeddings = self.embedder.encode(
            texts, normalize_embeddings=True, batch_size=32,
            show_progress_bar=True)
        for s in range(0, len(ids), 500):
            e = s + 500
            self.col.add(ids=ids[s:e], documents=texts[s:e],
                         embeddings=embeddings[s:e].tolist(),
                         metadatas=metas[s:e])
        self._load_bm25()
        print(f"[INFO] Loaded {len(pdfs)} PDFs, created {len(ids)} chunks")
        return len(ids)

    # ---- Retrieval ----
    def retrieve(self, query, k=TOP_K, mode="hybrid"):
        """mode: 'vector' or 'hybrid' (BM25 + vector via reciprocal rank fusion)."""
        if not self.docs:
            return []
        q = self.embedder.encode(QUERY_PREFIX + query,
                                 normalize_embeddings=True)
        pool = min(20, len(self.docs))
        vres = self.col.query(query_embeddings=[q.tolist()], n_results=pool)
        v_ids = vres["ids"][0]

        if mode == "vector":
            ranked = v_ids
        else:
            scores = self.bm25.get_scores(_tok(query))
            order = np.argsort(scores)[::-1][:pool]
            b_ids = [self.ids[i] for i in order if scores[i] > 0]
            fused = {}
            for lst in (v_ids, b_ids):
                for rank, _id in enumerate(lst):
                    fused[_id] = fused.get(_id, 0.0) + 1.0 / (60 + rank)
            ranked = sorted(fused, key=fused.get, reverse=True)

        top = ranked[:k]
        got = self.col.get(ids=top,
                           include=["documents", "metadatas", "embeddings"])
        by_id = {i: (d, m, e) for i, d, m, e in zip(
            got["ids"], got["documents"], got["metadatas"], got["embeddings"])}

        results = []
        for _id in top:
            doc, meta, emb = by_id[_id]
            results.append({
                "id": _id,
                "text": doc,
                "source": meta["source"],
                "page": meta["page"],
                "score": float(np.dot(q, np.asarray(emb))),
            })
        return results

    # ---- Generation ----
    @staticmethod
    def _build_prompt(question, chunks):
        ctx = "\n\n".join(
            f"[{i}] ({c['source']}, page {c['page']})\n{c['text']}"
            for i, c in enumerate(chunks, start=1))
        return f"Context:\n{ctx}\n\nQuestion: {question}"

    @staticmethod
    def _call_llm(prompt):
        if PROVIDER == "ollama":
            import requests  # needs ollama server running locally
            r = requests.post(
                "http://localhost:11434/api/chat",
                json={"model": OLLAMA_MODEL, "stream": False, "think": False,
                      "options": {"num_ctx": 8192, "temperature": 0.2},
                      "messages": [{"role": "system", "content": SYSTEM},
                                   {"role": "user", "content": prompt}]},
                timeout=900)
            r.raise_for_status()
            return (r.json()["message"].get("content") or "").strip()

        import anthropic  # needs ANTHROPIC_API_KEY in the environment
        client = anthropic.Anthropic()
        msg = client.messages.create(
            model=CLAUDE_MODEL, max_tokens=500, system=SYSTEM,
            messages=[{"role": "user", "content": prompt}])
        return msg.content[0].text
    # ---- Full pipeline ----
    def ask(self, question, k=TOP_K, mode="hybrid"):
        t0 = time.time()
        chunks = self.retrieve(question, k=k, mode=mode)
        t_retrieve = time.time() - t0
        top_score = max((c["score"] for c in chunks), default=0.0)

        if not chunks or top_score < MIN_SCORE:
            return {"answer": "I couldn't find this in the college documents, "
                              "so I can't answer it.",
                    "sources": [], "chunks": chunks, "score": top_score,
                    "confidence": "Low", "retrieve_s": t_retrieve,
                    "total_s": time.time() - t0}

        answer = self._call_llm(self._build_prompt(question, chunks))
        if not answer.strip():
            answer = "The model gave no answer. Relevant text from your documents:\n\n" + "\n\n".join(
                f"[{i}] {c['text'][:600]}..." for i, c in enumerate(chunks, start=1))
        seen, sources = set(), []
        for c in chunks:
            key = (c["source"], c["page"])
            if key not in seen:
                seen.add(key)
                sources.append(key)
        return {"answer": answer.strip(), "sources": sources, "chunks": chunks,
                "score": top_score, "confidence": confidence_label(top_score),
                "retrieve_s": t_retrieve, "total_s": time.time() - t0}


def print_result(question, res):
    print(f"\nQuestion: {question}\n")
    print(f"Answer:\n{res['answer']}\n")
    print("Sources:")
    if res["sources"]:
        for i, (src, page) in enumerate(res["sources"], start=1):
            print(f" [{i}] {src}, page {page}")
    else:
        print(" none")
    print(f"\nConfidence: {res['confidence']} (top retrieval score: "
          f"{res['score']:.2f})")
    print(f"[INFO] retrieval {res['retrieve_s']:.2f}s, total "
          f"{res['total_s']:.2f}s")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("ingest", "ask"):
        raise SystemExit(__doc__)
    rag = RAG()
    if sys.argv[1] == "ingest":
        rag.ingest()
    else:
        q = " ".join(sys.argv[2:]) or input("Question: ")
        print_result(q, rag.ask(q))   