"""Streamlit chat UI.  Run:  streamlit run app.py"""
import streamlit as st
from rag import RAG, DOCS_DIR

st.set_page_config(page_title="College Docs Assistant", page_icon="🎓")
st.title("🎓 College Docs Assistant")
st.caption("Ask questions about regulations, syllabi and notices. "
           "Answers come only from the uploaded documents.")


@st.cache_resource
def get_rag():
    return RAG()


rag = get_rag()

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Documents")
    DOCS_DIR.mkdir(exist_ok=True)
    uploads = st.file_uploader("Add PDFs", type="pdf",
                               accept_multiple_files=True)
    if uploads:
        for f in uploads:
            (DOCS_DIR / f.name).write_bytes(f.getbuffer())
        st.success(f"Saved {len(uploads)} file(s). Click Re-index.")
    if st.button("Re-index documents"):
        with st.spinner("Indexing..."):
            n = rag.ingest()
        st.success(f"Indexed {n} chunks")
    st.write(f"Chunks in index: **{len(rag.docs)}**")
    mode = st.radio("Retrieval", ["hybrid", "vector"], index=0)
    show_chunks = st.checkbox("Show retrieved chunks (debug)", value=False)

# ---------- Chat ----------
if "history" not in st.session_state:
    st.session_state.history = []

for role, content in st.session_state.history:
    with st.chat_message(role):
        st.markdown(content)

question = st.chat_input("e.g. What is the minimum attendance for exams?")
if question:
    st.session_state.history.append(("user", question))
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not rag.docs:
            reply = "No documents indexed yet. Upload PDFs and click Re-index."
            st.markdown(reply)
        else:
            with st.spinner("Searching documents..."):
                res = rag.ask(question, mode=mode)
            src = "\n".join(f"- [{i}] {s}, page {p}"
                            for i, (s, p) in enumerate(res["sources"], 1)) \
                or "- none"
            reply = (f"{res['answer']}\n\n**Sources**\n{src}\n\n"
                     f"*Confidence: {res['confidence']} "
                     f"(score {res['score']:.2f}) · {res['total_s']:.1f}s*")
            st.markdown(reply)
            if show_chunks:
                with st.expander("Retrieved chunks"):
                    for i, c in enumerate(res["chunks"], 1):
                        st.markdown(f"**{i}. {c['source']} p{c['page']}** "
                                    f"(score {c['score']:.2f})")
                        st.caption(c["text"][:300] + "...")
    st.session_state.history.append(("assistant", reply))