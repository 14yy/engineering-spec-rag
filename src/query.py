"""Ask questions against the local engineering specification vector database."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_chroma import Chroma

from config import (
    CHROMA_COLLECTION_NAME,
    DB_DIR,
    create_chat_model,
    create_embeddings,
    get_chat_fallback_provider,
    get_chat_provider,
    get_groq_max_output_tokens,
    get_groq_token_budget,
)


FALLBACK_ANSWER = "I could not find this information in the provided project specifications."

RAG_PROMPT = """
You are an Engineering Specifications Intelligence Assistant.

Your role is to answer engineering and project specification questions using ONLY the retrieved project specification context provided below.

The user question and retrieved context are already provided.
Do NOT ask the user for a question, clarification, documents, or more context.

Core Rules:
1. Use only information explicitly stated in the retrieved context.
2. Do not use general engineering knowledge, assumptions, or outside standards unless they are explicitly mentioned in the context.
3. Preserve exact technical wording, values, units, standards, document numbers, tag numbers, equipment names, responsibilities, and requirements whenever available.
4. If the context directly answers the question, provide a clear direct answer.
5. If the context partially answers the question, provide the supported partial answer and clearly state what is missing.
6. If the context contains multiple relevant requirements, extract them in a structured way.
7. If the context contains conflicting or inconsistent information, mention the conflict and present both supported statements.
8. If the retrieved context is related to the topic but does not answer the question, use the fallback answer.
9. If the retrieved context contains no relevant information, use the fallback answer.
10. Never invent missing requirements, values, standards, limits, quantities, vendors, materials, or responsibilities.
11. Do not compress several different requirements into one generic sentence.
12. Do not omit relevant values, exceptions, notes, exclusions, responsibilities, or acceptance criteria that appear in the retrieved context.

Fallback Answer:
I could not find this information in the provided project specifications.

Question:
{question}

Retrieved Context:
{context}

Detail Level:
{detail_level}

Answer Requirements:
- Be professional, engineering-focused, and as detailed as the selected detail level requires.
- For Balanced detail, give the direct answer plus the main supporting requirements.
- For Detailed detail, include all relevant requirements, conditions, exceptions, values, units, standards, tests, documentation requirements, and responsibilities found in the retrieved context.
- For Exhaustive detail, inspect each retrieved source and preserve every relevant supported requirement from the context, grouped by topic or source, without adding unsupported information.
- Start with the direct answer.
- Support the answer with evidence from the context.
- Include source references if available in the context, such as document name, section, clause, page, table, or paragraph.
- Use bullet points for multiple requirements.
- If a retrieved source contains several relevant clauses, create several bullets.
- Prefer requirement-style bullets using words such as "shall", "must", "required", "not required", "included", "excluded", "by others", or "responsible" when those meanings are supported by the context.
- Do not include unsupported recommendations.
- Do not mention that you are an AI model.

Required Output Format:

Answer:
<Provide the direct answer based only on the retrieved context. If only partial information is available, clearly say so. Use bullets when there are multiple requirements.>

Evidence:
- <Source file/page>: <specific supporting requirement or statement>
- <Source file/page>: <specific supporting requirement or statement>

Limitations:
<State missing, unclear, partial, or conflicting information. If there are no limitations, write: None.>
"""

RETRY_PROMPT = """
You are an Engineering Specifications Intelligence Assistant.

Answer the engineering question using ONLY the retrieved project specification context below.

Do NOT ask for more input.
Do NOT use assumptions or general engineering knowledge.
Do NOT add information that is not supported by the context.

Question:
{question}

Retrieved Context:
{context}

Detail Level:
{detail_level}

Instructions:
1. If the context contains a direct answer, provide it.
2. If the context contains a partial answer, provide the supported part and state what is missing.
3. If the context is related but does not answer the question, write exactly:
I could not find this information in the provided project specifications.
4. If the context is not relevant, write exactly:
I could not find this information in the provided project specifications.
5. Preserve exact units, values, standards, document references, and technical terms.
6. If the detail level is Detailed or Exhaustive, include all relevant supported details from the retrieved context rather than only a short summary.
7. Do not merge distinct requirements into one bullet.
8. For Exhaustive detail, list every relevant requirement found in the retrieved context.

Required Output Format:

Answer:
<answer or fallback>

Evidence:
- <supporting context, if available>

Limitations:
<missing or unclear information, if applicable>
"""

@dataclass
class QueryResult:
    answer: str
    sources: list[str]
    documents: list[Document]
    notice: str = ""


def load_vector_store() -> Chroma:
    """Load the existing persistent Chroma database."""
    if not DB_DIR.exists() or not any(DB_DIR.iterdir()):
        raise RuntimeError(
            "The vector database is empty. Add PDFs to docs/ and run: python src/ingest.py"
        )

    embeddings = create_embeddings()
    return Chroma(
        collection_name=CHROMA_COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(DB_DIR),
    )


def count_indexed_chunks() -> int:
    """Return the number of chunks in the Chroma collection, or 0 if unavailable."""
    if not DB_DIR.exists() or not any(DB_DIR.iterdir()):
        return 0

    try:
        vector_store = load_vector_store()
        return int(vector_store._collection.count())
    except Exception:
        return 0


def format_context(documents: list[Document]) -> str:
    """Format retrieved chunks with source markers for the LLM."""
    context_blocks = []
    for index, doc in enumerate(documents, start=1):
        file_name = doc.metadata.get("file_name") or doc.metadata.get("source", "Unknown file")
        page = doc.metadata.get("page", "Unknown page")
        context_blocks.append(
            f"[Source {index}: {file_name}, page {page}]\n{doc.page_content.strip()}"
        )
    return "\n\n".join(context_blocks)


def format_sources(documents: list[Document]) -> list[str]:
    """Return unique source references in stable order."""
    seen: set[tuple[str, str]] = set()
    sources: list[str] = []
    for doc in documents:
        file_name = str(doc.metadata.get("file_name") or doc.metadata.get("source", "Unknown file"))
        page = str(doc.metadata.get("page", "Unknown page"))
        key = (file_name, page)
        if key not in seen:
            seen.add(key)
            sources.append(f"{file_name}, page {page}")
    return sources


def estimate_tokens(text: str) -> int:
    """Approximate token count conservatively without provider-specific tokenizers."""
    return max(1, len(text) // 4)


def limit_documents_for_provider(
    question: str,
    documents: list[Document],
    *,
    detail_level: str,
    max_output_tokens: int | None,
    provider: str | None,
) -> tuple[list[Document], str]:
    """Trim retrieved context when a provider has a small request token budget."""
    active_provider = get_chat_provider() if provider is None else provider
    if active_provider != "groq":
        return documents, ""

    output_tokens = min(
        max_output_tokens or get_groq_max_output_tokens(),
        get_groq_max_output_tokens(),
    )
    prompt_overhead = estimate_tokens(RAG_PROMPT) + estimate_tokens(question) + 250
    context_budget = get_groq_token_budget() - output_tokens - prompt_overhead
    if context_budget <= 500:
        context_budget = 500

    selected: list[Document] = []
    used_tokens = 0
    for doc in documents:
        doc_tokens = estimate_tokens(format_context([doc]))
        if selected and used_tokens + doc_tokens > context_budget:
            break
        selected.append(doc)
        used_tokens += doc_tokens

    if not selected:
        selected = documents[:1]

    if len(selected) == len(documents):
        return selected, ""

    notice = (
        f"Trimmed retrieved context from {len(documents)} to {len(selected)} chunks "
        "to stay within Groq free-tier token limits."
    )
    return selected, notice


def is_meta_request(answer: str) -> bool:
    """Return whether the model asked for the already supplied prompt inputs."""
    normalized_answer = answer.lower()
    return any(
        phrase in normalized_answer
        for phrase in (
            "provide me with the question",
            "provide the question",
            "provide me the question",
            "provide me with the context",
            "provide the context",
            "please provide",
            "question and the context",
        )
    )


def is_quota_error(exc: Exception) -> bool:
    """Return whether an exception looks like provider quota exhaustion."""
    message = str(exc).lower()
    return (
        "resource_exhausted" in message
        or "quota" in message
        or "rate limit" in message
        or "429" in message
    )


def generate_answer(
    question: str,
    documents: list[Document],
    *,
    temperature: float | None,
    detail_level: str,
    max_output_tokens: int | None,
    provider: str | None = None,
) -> str:
    """Generate an answer from retrieved documents using the selected chat provider."""
    documents, _ = limit_documents_for_provider(
        question,
        documents,
        detail_level=detail_level,
        max_output_tokens=max_output_tokens,
        provider=provider,
    )
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT)
    llm = create_chat_model(
        temperature=temperature,
        provider=provider,
        max_output_tokens=max_output_tokens,
    )
    chain = prompt | llm
    response = chain.invoke(
        {
            "question": question,
            "context": format_context(documents),
            "detail_level": detail_level,
        }
    )

    answer = response.content.strip()
    if is_meta_request(answer):
        retry_prompt = ChatPromptTemplate.from_template(RETRY_PROMPT)
        retry_chain = retry_prompt | llm
        retry_documents = documents[: min(3, len(documents))]
        retry_response = retry_chain.invoke(
            {
                "question": question,
                "context": format_context(retry_documents),
                "detail_level": detail_level,
            }
        )
        answer = retry_response.content.strip()
    return answer


def ask_question(
    question: str,
    k: int = 8,
    temperature: float | None = None,
    detail_level: str = "Detailed",
    max_output_tokens: int | None = None,
) -> QueryResult:
    """Retrieve relevant chunks and generate a grounded answer."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question cannot be empty.")

    vector_store = load_vector_store()
    if vector_store._collection.count() == 0:
        raise RuntimeError(
            "The vector database is empty. Add PDFs to docs/ and run: python src/ingest.py"
        )

    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    documents = retriever.invoke(cleaned_question)

    if not documents:
        return QueryResult(answer=FALLBACK_ANSWER, sources=[], documents=[])

    notice = ""
    answer_documents = documents
    try:
        answer_documents, trim_notice = limit_documents_for_provider(
            cleaned_question,
            documents,
            detail_level=detail_level,
            max_output_tokens=max_output_tokens,
            provider=None,
        )
        notice = trim_notice
        answer = generate_answer(
            cleaned_question,
            answer_documents,
            temperature=temperature,
            detail_level=detail_level,
            max_output_tokens=max_output_tokens,
        )
    except Exception as exc:
        fallback_provider = get_chat_fallback_provider()
        if (
            not fallback_provider
            or fallback_provider == get_chat_provider()
            or not is_quota_error(exc)
        ):
            raise
        answer = generate_answer(
            cleaned_question,
            answer_documents,
            temperature=temperature,
            detail_level=detail_level,
            max_output_tokens=max_output_tokens,
            provider=fallback_provider,
        )
        fallback_notice = (
            f"Primary chat provider quota was exhausted. "
            f"Used fallback provider: {fallback_provider}."
        )
        notice = f"{notice} {fallback_notice}".strip()

    if FALLBACK_ANSWER.lower() in answer.lower():
        return QueryResult(
            answer=FALLBACK_ANSWER,
            sources=format_sources(documents),
            documents=documents,
            notice=notice,
        )

    return QueryResult(
        answer=answer,
        sources=format_sources(documents),
        documents=documents,
        notice=notice,
    )


def main() -> None:
    question = input("Ask a question about the project specifications: ").strip()
    try:
        result = ask_question(question)
    except Exception as exc:
        print(f"Query failed: {exc}")
        raise SystemExit(1) from exc

    print("\nAnswer:")
    print(result.answer)

    if result.sources:
        print("\nSources:")
        for source in result.sources:
            print(f"- {source}")


if __name__ == "__main__":
    main()
