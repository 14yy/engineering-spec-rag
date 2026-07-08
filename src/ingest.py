"""Index engineering specification PDFs into a local Chroma vector database."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from pypdf import PdfReader

from config import (
    CHROMA_COLLECTION_NAME,
    DB_DIR,
    DOCS_DIR,
    create_embeddings,
    ensure_project_dirs,
    get_gemini_ingest_batch_delay_seconds,
    get_gemini_ingest_batch_size,
    get_gemini_resume_index,
    get_embedding_provider,
    get_ollama_ingest_batch_size,
    get_ollama_ingest_retries,
    get_ollama_ingest_retry_delay_seconds,
)


CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


def find_pdf_files(docs_dir: Path = DOCS_DIR) -> list[Path]:
    """Return all PDF files in docs_dir."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Docs folder not found: {docs_dir}")

    pdf_files = sorted(docs_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {docs_dir}. Add project specification PDFs and try again."
        )
    return pdf_files


def load_pdfs(pdf_files: list[Path]) -> list[Document]:
    """Load PDF pages and normalize metadata for traceable retrieval."""
    documents: list[Document] = []
    for pdf_path in pdf_files:
        try:
            reader = PdfReader(str(pdf_path))
        except Exception as exc:
            raise RuntimeError(f"Failed to read PDF: {pdf_path.name}") from exc

        for page_index, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": pdf_path.name,
                        "file_name": pdf_path.name,
                        "page": page_index,
                    },
                )
            )

    if not documents:
        raise RuntimeError("PDF loading completed, but no text pages were extracted.")
    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    """Split pages into retrieval-sized chunks while preserving source metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    # Drop blank chunks that can appear in scanned or mostly graphical PDFs.
    chunks = [chunk for chunk in chunks if chunk.page_content.strip()]
    if not chunks:
        raise RuntimeError(
            "No searchable text was extracted. Check whether the PDFs are scanned images."
        )
    return chunks


def reset_vector_database(db_dir: Path = DB_DIR) -> None:
    """Remove the existing local Chroma database before rebuilding the index."""
    if db_dir.exists():
        shutil.rmtree(db_dir)
    db_dir.mkdir(parents=True, exist_ok=True)


def count_existing_chunks(embedding) -> int:
    """Return the current number of indexed chunks, or 0 if no index exists."""
    if not DB_DIR.exists() or not any(DB_DIR.iterdir()):
        return 0

    vector_store = Chroma(
        collection_name=CHROMA_COLLECTION_NAME,
        embedding_function=embedding,
        persist_directory=str(DB_DIR),
    )
    return int(vector_store._collection.count())


def add_batch_with_retries(
    vector_store: Chroma,
    batch: list[Document],
    *,
    retries: int,
    retry_delay_seconds: float,
) -> None:
    """Add one batch, retrying transient local model server failures."""
    for attempt in range(retries + 1):
        try:
            vector_store.add_documents(batch)
            return
        except Exception:
            if attempt >= retries:
                raise
            wait_seconds = retry_delay_seconds * (attempt + 1)
            print(f"Batch failed. Retrying in {wait_seconds:g}s...")
            time.sleep(wait_seconds)


def index_ollama_chunks(chunks: list[Document], embeddings) -> None:
    """Index chunks through Ollama in small batches to avoid runner overload."""
    vector_store = Chroma(
        collection_name=CHROMA_COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(DB_DIR),
    )
    batch_size = get_ollama_ingest_batch_size()
    retries = get_ollama_ingest_retries()
    retry_delay_seconds = get_ollama_ingest_retry_delay_seconds()
    total_batches = (len(chunks) + batch_size - 1) // batch_size

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        batch_number = (start // batch_size) + 1
        print(
            f"Indexing Ollama batch {batch_number}/{total_batches} "
            f"({len(batch)} chunks)..."
        )
        add_batch_with_retries(
            vector_store,
            batch,
            retries=retries,
            retry_delay_seconds=retry_delay_seconds,
        )


def index_chunks(chunks: list[Document]) -> None:
    """Index chunks, throttling Gemini free-tier embedding requests when needed."""
    embeddings = create_embeddings()
    provider = get_embedding_provider()
    if provider == "ollama":
        index_ollama_chunks(chunks, embeddings)
        return

    if provider != "gemini":
        Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=CHROMA_COLLECTION_NAME,
            persist_directory=str(DB_DIR),
        )
        return

    existing_count = count_existing_chunks(embeddings) if get_gemini_resume_index() else 0
    if existing_count:
        if existing_count >= len(chunks):
            print(f"Index already contains {existing_count} chunks. Nothing to add.")
            return
        print(
            f"Resuming Gemini indexing: {existing_count}/{len(chunks)} chunks "
            "already indexed."
        )
        chunks = chunks[existing_count:]

    vector_store = Chroma(
        collection_name=CHROMA_COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(DB_DIR),
    )
    batch_size = get_gemini_ingest_batch_size()
    delay_seconds = get_gemini_ingest_batch_delay_seconds()
    total_batches = (len(chunks) + batch_size - 1) // batch_size

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        batch_number = (start // batch_size) + 1
        print(
            f"Indexing batch {batch_number}/{total_batches} "
            f"({len(batch)} chunks)..."
        )
        vector_store.add_documents(batch)
        if batch_number < total_batches and delay_seconds:
            print(f"Waiting {delay_seconds:g}s for Gemini free-tier quota...")
            time.sleep(delay_seconds)


def ingest_documents(docs_dir: Path = DOCS_DIR) -> int:
    """Build the persistent Chroma index and return the number of indexed chunks."""
    ensure_project_dirs()

    pdf_files = find_pdf_files(docs_dir)
    documents = load_pdfs(pdf_files)
    chunks = split_documents(documents)

    if get_embedding_provider() != "gemini" or not get_gemini_resume_index():
        reset_vector_database()
    elif not DB_DIR.exists() or not any(DB_DIR.iterdir()):
        reset_vector_database()

    index_chunks(chunks)
    return len(chunks)


def main() -> None:
    try:
        chunk_count = ingest_documents()
    except Exception as exc:
        print(f"Ingestion failed: {exc}")
        raise SystemExit(1) from exc

    print(f"Ingestion complete. Indexed {chunk_count} chunks into {DB_DIR}.")


if __name__ == "__main__":
    main()
