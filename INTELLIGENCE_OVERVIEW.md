# Engineering Specifications Intelligence Assistant

## What We Built

This project is an intelligent assistant for engineering specification documents. It turns a folder of project PDF specifications into a searchable knowledge base that can answer natural language questions with traceable references back to the original files and pages.

Instead of manually opening many PDFs, scanning long specification sections, and comparing scattered requirements, the user can ask questions such as:

```text
What coating system is required for buried carbon steel piping?
```

The assistant retrieves the most relevant specification passages, passes only that context to a language model, and returns a concise answer with source references.

## Why It Is Intelligent

The intelligence comes from combining document retrieval with a language model. The app does not simply search for exact keywords. It converts specification text into embeddings, stores those embeddings in a vector database, and uses semantic similarity to find relevant chunks even when the question is phrased differently from the document text.

The assistant then uses a controlled prompt to answer only from the retrieved project context. If the indexed specifications do not contain enough information, it is designed to say:

```text
I could not find this information in the provided project specifications.
```

This makes the assistant more reliable for engineering use because it is grounded in project documents rather than general internet knowledge or model assumptions.

## Problems It Solves

Engineering specification packages are often large, repetitive, and distributed across many PDFs. Important requirements may be buried in different sections, tables, clauses, or discipline-specific documents. This creates several practical problems:

- Engineers spend time manually searching through PDFs.
- Requirements can be missed when wording differs between documents.
- Teams may rely on memory instead of verified project text.
- New engineers need time to understand where requirements are located.
- Design, procurement, QA/QC, and construction questions often need fast source-backed answers.

This assistant reduces that friction by providing one question interface over the specification set.

## How It Works

The workflow has two main stages.

First, ingestion:

```text
PDF specifications -> text extraction -> page metadata -> chunking -> embeddings -> Chroma vector database
```

During ingestion, the app:

- Reads PDFs from `docs/`.
- Extracts text page by page using `pypdf`.
- Preserves file name and page number metadata.
- Splits long pages into manageable chunks.
- Generates embeddings using the configured provider.
- Stores the indexed chunks in the local `db/` folder.

Second, question answering:

```text
User question -> semantic retrieval -> top document chunks -> grounded LLM answer -> source references
```

During query time, the app:

- Converts the user question into the same embedding space.
- Retrieves the most relevant chunks from Chroma.
- Builds a context package with source markers.
- Sends the question and retrieved context to the selected chat model.
- Returns the answer, source file names, page numbers, and retrieved excerpts.

## Current Model Setup

The project now supports three model providers:

- `ollama`: local, private, no API billing.
- `gemini`: cloud-based Google Gemini API.
- `openai`: cloud-based OpenAI API.

The current performance-oriented setup can use local Ollama embeddings with a stronger cloud chat model:

```text
EMBEDDING_PROVIDER=ollama
CHAT_PROVIDER=groq
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
GROQ_CHAT_MODEL=llama-3.1-8b-instant
```

This means:

- `nomic-embed-text` handles semantic search embeddings.
- Groq generates answers from retrieved context.
- PDF indexing stays local and avoids cloud embedding quota.
- Final answer generation uses a stronger cloud model for better reasoning.

## Traceability And Control

The assistant is intentionally designed for traceability. It does not just produce an answer; it also exposes where the answer came from.

The Streamlit app shows:

- Indexed chunk count.
- Answer output.
- Source references.
- Retrieved context excerpts.

This helps the user check whether the answer is supported by the actual specification text.

## Why This Matters For Engineering Work

In engineering environments, an answer is useful only if it can be traced back to the governing document. A general chatbot may give a fluent answer, but that is not enough for specification-driven work. The important question is:

```text
Where does the project specification say that?
```

This app is built around that requirement. It gives engineers a faster way to find relevant clauses while still keeping the original documents as the source of authority.

## Example Use Cases

- Find material requirements from project specifications.
- Search coating, painting, insulation, testing, or installation clauses.
- Locate instrument, cable, valve, junction box, or piping requirements.
- Compare discipline-specific requirements across multiple specification PDFs.
- Support design reviews with source-backed answers.
- Help new team members navigate a large project specification package.
- Reduce repeated manual PDF searching during engineering and procurement tasks.

## What Makes It Different From A Normal PDF Search

Normal PDF search depends heavily on exact words. If the document says "underground piping" and the user asks about "buried piping", keyword search may miss relevant content.

This assistant uses semantic retrieval, so it can find conceptually related passages even when the wording is not identical. It also summarizes retrieved passages into a direct answer, while still showing the source text for verification.

## Current Limitations

The assistant depends on the quality of extracted PDF text. Scanned image-only PDFs may require OCR before indexing.

The assistant answers only from retrieved context. If the relevant passage is not extracted, not indexed, or not retrieved, the app may return the fallback answer even if the information exists somewhere in the original PDFs.

Local Ollama models are free and private, but smaller models may be less accurate than larger cloud models. For high-stakes engineering decisions, the user should verify the cited source passages before final use.

## Value Summary

This project converts engineering specification PDFs into a practical intelligence layer:

```text
Static documents -> searchable knowledge base -> traceable engineering answers
```

It improves speed, consistency, and document traceability while keeping the engineering specifications as the single source of truth.
