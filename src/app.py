"""Streamlit interface for the Engineering Specifications RAG assistant."""

from __future__ import annotations

from pathlib import Path
import re

import streamlit as st

from ingest import ingest_documents
from query import FALLBACK_ANSWER, ask_question, count_indexed_chunks
from config import DOCS_DIR, ensure_project_dirs, get_max_output_tokens, get_temperature


def safe_pdf_name(file_name: str) -> str:
    """Return a safe local PDF file name while preserving readable names."""
    name = Path(file_name).name
    stem = Path(name).stem or "uploaded_spec"
    safe_stem = re.sub(r"[^A-Za-z0-9._ -]+", "_", stem).strip(" ._")
    return f"{safe_stem or 'uploaded_spec'}.pdf"


def save_uploaded_pdfs(uploaded_files, replace_existing: bool) -> list[Path]:
    """Persist uploaded PDFs into docs/ for indexing."""
    ensure_project_dirs()
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    if replace_existing:
        for pdf_path in DOCS_DIR.glob("*.pdf"):
            pdf_path.unlink()

    saved_paths: list[Path] = []
    for uploaded_file in uploaded_files:
        target_path = DOCS_DIR / safe_pdf_name(uploaded_file.name)
        target_path.write_bytes(uploaded_file.getbuffer())
        saved_paths.append(target_path)
    return saved_paths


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

    uploaded_pdfs = st.file_uploader(
        "Upload specification PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload PDFs, then build an index for this app session.",
    )
    replace_existing = st.checkbox(
        "Replace existing PDFs before indexing",
        value=False,
        help="Use this when you want the index to contain only the newly uploaded PDFs.",
    )
    if st.button("Upload and index PDFs", disabled=not uploaded_pdfs):
        with st.spinner("Saving uploaded PDFs and building the index..."):
            try:
                saved_paths = save_uploaded_pdfs(uploaded_pdfs, replace_existing)
                chunk_count = ingest_documents()
            except Exception as exc:
                st.error(f"Upload/indexing failed: {exc}")
            else:
                st.success(
                    f"Saved {len(saved_paths)} PDF(s) and indexed {chunk_count} chunks."
                )
                st.rerun()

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
