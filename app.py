

import streamlit as st
from rag import RAG, DOCS_DIR


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="College Docs Assistant",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 College Documents Assistant")

st.caption(
    "Ask questions about regulations, syllabi and notices. "
    "Answers are generated using the uploaded college documents."
)


# ---------------- RAG INITIALIZATION ----------------

@st.cache_resource
def get_rag():
    return RAG()


rag = get_rag()


# ---------------- DOCUMENT MANAGEMENT ----------------

with st.sidebar:
    st.header("Documents")

    DOCS_DIR.mkdir(exist_ok=True)

    uploads = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploads:
        for file in uploads:
            file_path = DOCS_DIR / file.name
            file_path.write_bytes(file.getbuffer())

        st.success(
            f"{len(uploads)} PDF file(s) uploaded successfully."
        )

    if st.button("Re-index documents"):
        with st.spinner("Indexing documents..."):
            try:
                n = rag.ingest()
                st.success(f"Successfully indexed {n} chunks.")
            except SystemExit as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"Indexing failed: {e}")

    st.write(f"Chunks in index: **{len(rag.docs)}**")


# ---------------- RETRIEVAL SETTINGS ----------------

with st.sidebar:
    st.divider()
    st.header("Retrieval Settings")

    mode = st.radio(
        "Select retrieval method",
        options=["hybrid", "vector"],
        index=0,
        format_func=lambda x: x.capitalize()
    )

    show_chunks = st.checkbox(
        "Show retrieved chunks (debug)",
        value=False
    )
