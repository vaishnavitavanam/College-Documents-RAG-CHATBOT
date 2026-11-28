# College Docs RAG Chatbot
An AI-powered College Documents RAG Chatbot that enables students to ask questions about college PDFs, including academic regulations, syllabi, notices, and handbooks. It uses hybrid retrieval (BM25 and vector embeddings) to find relevant information and generates context-based answers using LLMs, along with source document names and page citations.

## Setup
```bash
pip install -r requirements.txt
mkdir docs            # put your PDFs here
```

Choose an LLM:
- **Claude API:** `export ANTHROPIC_API_KEY=...` (optional: `CLAUDE_MODEL=...`)
- **Free/local (Ollama):** install Ollama, run `ollama pull llama3.1:8b`, then
  `export LLM_PROVIDER=ollama`

## Run
```bash
python rag.py ingest                         # build the index
python rag.py ask "minimum attendance for exams?"
streamlit run app.py                         # chat UI
python evaluate.py                           # vector vs hybrid comparison
```

## Files
| File | Purpose |
|---|---|
| `rag.py` | Load PDFs, chunk, embed, store, retrieve, generate |
| `app.py` | Streamlit chat UI with upload and debug view |
| `evaluate.py` | Hit@k and MRR for vector vs hybrid retrieval |
| `eval_questions.csv` | Your test questions (replace with 30-50 real ones) |

## Ideas to extend
- Add a reranker (`BAAI/bge-reranker-base`) after retrieval
- Compare chunk sizes by changing `CHUNK_WORDS` and re-running `evaluate.py`
- OCR for scanned PDFs (`pytesseract`)
- Faithfulness scoring with RAGAS or an LLM judge