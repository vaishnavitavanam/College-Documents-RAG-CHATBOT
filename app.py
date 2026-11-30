
"""Streamlit chat UI.
Run: streamlit run app.py
"""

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
