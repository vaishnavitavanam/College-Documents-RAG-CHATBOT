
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


# ---------------- CHAT HISTORY ----------------

if "history" not in st.session_state:
    st.session_state.history = []


for role, content in st.session_state.history:
    with st.chat_message(role):
        st.markdown(content)


# ---------------- CHAT INPUT ----------------

question = st.chat_input(
    "Ask a question about your college documents..."
)


# ---------------- QUESTION ANSWERING ----------------

if question:

    st.session_state.history.append(("user", question))

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        if not rag.docs:

            reply = (
                "No documents indexed yet. "
                "Please upload PDFs and click Re-index documents."
            )

            st.warning(reply)

        else:

            with st.spinner("Searching documents and generating answer..."):

                try:
                    res = rag.ask(
                        question,
                        mode=mode
                    )

                    reply = res["answer"]

                    # Display answer
                    st.markdown(reply)

                    # Display source documents
                    st.subheader("Sources")

                    if res["sources"]:
                        for i, (source, page) in enumerate(
                            res["sources"], start=1
                        ):
                            st.write(
                                f"{i}. {source}, Page {page}"
                            )
                    else:
                        st.write("No sources found.")

                    # Display confidence and performance
                    st.subheader("Response Details")

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Confidence",
                        res["confidence"]
                    )

                    col2.metric(
                        "Retrieval Score",
                        f"{res['score']:.2f}"
                    )

                    col3.metric(
                        "Total Time",
                        f"{res['total_s']:.2f}s"
                    )

                    st.caption(
                        f"Retrieval time: {res['retrieve_s']:.2f}s"
                    )

                    # Display retrieved chunks for debugging
                    if show_chunks:
                        with st.expander("Retrieved Chunks"):

                            if res["chunks"]:
                                for i, chunk in enumerate(
                                    res["chunks"], start=1
                                ):
                                    st.markdown(
                                        f"**{i}. {chunk['source']} "
                                        f"- Page {chunk['page']}**"
                                    )

                                    st.caption(
                                        f"Similarity score: "
                                        f"{chunk['score']:.2f}"
                                    )

                                    text = chunk["text"]

                                    st.write(
                                        text[:300] +
                                        ("..." if len(text) > 300 else "")
                                    )

                                    st.divider()
                            else:
                                st.write("No retrieved chunks.")

                except Exception as e:

                    reply = f"An error occurred: {e}"
                    st.error(reply)

    st.session_state.history.append(("assistant", reply))
