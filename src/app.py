"""Streamlit interface for the Engineering Specifications RAG assistant."""

from __future__ import annotations

import streamlit as st

from ingest import ingest_documents
from query import FALLBACK_ANSWER, ask_question, count_indexed_chunks
from config import get_max_output_tokens, get_temperature


st.set_page_config(
    page_title="Engineering Specifications Intelligence Assistant",
    layout="wide",
)

st.title("Engineering Specifications Intelligence Assistant")

with st.sidebar:
    st.header("Index")
    indexed_chunks = count_indexed_chunks()
    if indexed_chunks:
        st.metric("Indexed chunks", indexed_chunks)
    else:
        st.info("No indexed documents found.")

    if st.button("Re-index documents", type="primary"):
        with st.spinner("Indexing PDFs from docs/..."):
            try:
                chunk_count = ingest_documents()
            except Exception as exc:
                st.error(f"Indexing failed: {exc}")
            else:
                st.success(f"Indexing complete. Indexed {chunk_count} chunks.")
                st.rerun()

    st.header("Answer Settings")
    retrieved_chunks = st.slider(
        "Retrieved chunks",
        min_value=3,
        max_value=30,
        value=12,
        help="How many specification chunks to send to the answer model.",
    )
    detail_level = st.selectbox(
        "Detail level",
        options=["Balanced", "Detailed", "Exhaustive"],
        index=1,
        help="Controls how much supported detail the answer should include.",
    )
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=float(get_temperature()),
        step=0.1,
        help="Lower is more deterministic; higher is more flexible but less strict.",
    )
    max_output_tokens = st.slider(
        "Max output tokens",
        min_value=512,
        max_value=4096,
        value=int(get_max_output_tokens()),
        step=256,
        help="Higher values allow longer answers when the model supports them.",
    )


question = st.text_input(
    "Question",
    placeholder="Example: What coating system is required for buried carbon steel piping?",
)

if st.button("Ask", disabled=not question.strip()):
    with st.spinner("Searching specifications..."):
        try:
            result = ask_question(
                question,
                k=retrieved_chunks,
                temperature=temperature,
                detail_level=detail_level,
                max_output_tokens=max_output_tokens,
            )
        except Exception as exc:
            st.error(str(exc))
        else:
            if result.notice:
                st.warning(result.notice)

            st.subheader("Answer")
            st.write(result.answer or FALLBACK_ANSWER)

            st.subheader("Source References")
            if result.sources:
                for source in result.sources:
                    st.write(f"- {source}")
            else:
                st.write("No source references available.")

            with st.expander("Retrieved Context Excerpts"):
                if result.documents:
                    for index, doc in enumerate(result.documents, start=1):
                        file_name = doc.metadata.get("file_name") or doc.metadata.get(
                            "source", "Unknown file"
                        )
                        page = doc.metadata.get("page", "Unknown page")
                        st.markdown(f"**Excerpt {index}: {file_name}, page {page}**")
                        st.write(doc.page_content.strip())
                        st.divider()
                else:
                    st.write("No retrieved context available.")
