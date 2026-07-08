# Engineering Specifications Intelligence Assistant

A local Retrieval-Augmented Generation (RAG) MVP for searching engineering specification PDFs. Place project specification PDFs in `docs/`, build a local Chroma vector database, and ask traceable natural language questions.

The assistant is designed to answer only from the indexed documents. If the retrieved specifications do not contain the answer, it returns:

```text
I could not find this information in the provided project specifications.
```

## Project Structure

```text
engineering-spec-rag/
├── docs/
├── db/
├── src/
│   ├── ingest.py
│   ├── query.py
│   ├── app.py
│   └── config.py
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Create your environment file:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and choose the model provider. The recommended hybrid setup uses local Ollama retrieval with Groq answer generation and Ollama fallback:

```text
LLM_PROVIDER=ollama
EMBEDDING_PROVIDER=ollama
CHAT_PROVIDER=groq
CHAT_FALLBACK_PROVIDER=ollama
TEMPERATURE=0.1
MAX_OUTPUT_TOKENS=2048
GROQ_API_KEY=your_groq_api_key_here
GROQ_CHAT_MODEL=llama-3.1-8b-instant
GROQ_BASE_URL=https://api.groq.com/openai/v1
GROQ_TOKEN_BUDGET=5600
GROQ_MAX_OUTPUT_TOKENS=1024
GOOGLE_API_KEY=your_google_ai_studio_api_key_here
GEMINI_CHAT_MODEL=gemini-2.5-flash-lite
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
OLLAMA_CHAT_MODEL=gemma3:1b
OLLAMA_NUM_CTX=8192
OLLAMA_INGEST_BATCH_SIZE=8
OLLAMA_INGEST_RETRIES=3
OLLAMA_INGEST_RETRY_DELAY_SECONDS=10
```

Install Ollama, then download the local models:

```powershell
ollama pull nomic-embed-text
ollama pull gemma3:1b
```

This keeps PDF indexing local through Ollama embeddings, while Groq is used only for answer generation. If Groq quota is exhausted, the app falls back to the local Ollama chat model.

To use Gemini for answers instead, set `CHAT_PROVIDER=gemini` and add your Google API key. To use only local Ollama, set `CHAT_PROVIDER=ollama` and leave `CHAT_FALLBACK_PROVIDER` empty.

To use the OpenAI API instead, set `LLM_PROVIDER=openai` and add your OpenAI API key:

```text
LLM_PROVIDER=openai
EMBEDDING_PROVIDER=openai
CHAT_PROVIDER=openai
TEMPERATURE=0.1
OPENAI_API_KEY=your_openai_api_key_here
EMBEDDING_MODEL=text-embedding-3-small
CHAT_MODEL=gpt-4o-mini
```

## Add Documents

Place one or more engineering specification PDFs in:

```text
docs/
```

Examples of supported topics include requirements, standards, materials, testing, coatings, instruments, cables, valves, junction boxes, and similar project specification content.

## Build the Index

Run ingestion from the project root:

```powershell
python src/ingest.py
```

This will:

- Load all PDFs from `docs/`
- Extract text by page
- Split pages into searchable chunks
- Preserve file name and page number metadata
- Generate embeddings with the configured provider
- Store the local Chroma database in `db/`

With the Ollama setup, indexing runs locally and does not consume API quota.

## Ask from the Command Line

```powershell
python src/query.py
```

Type a question when prompted. The answer includes source file names and page numbers when supporting context is found.

## Run the Streamlit App

```powershell
streamlit run src/app.py
```

The app includes:

- Current indexed chunk count
- PDF upload and indexing controls
- A re-index button for PDFs already saved in `docs/`
- Question input
- Retrieved chunk, detail-level, and output-length controls
- Answer output
- Source references
- Retrieved context excerpts for traceability

For Streamlit Cloud, upload PDFs from the sidebar and click **Upload and index
PDFs**. The uploaded files and vector index live in the running app session; do
not commit private PDFs or generated Chroma files to GitHub.

## Generate Evaluation Datasets

After indexing, generate a RAGAS synthetic testset from the indexed chunks:

```powershell
python scripts/generate_ragas_testset.py --testset-size 20 --max-chunks 40 --max-output-tokens 4096 --max-workers 1
```

This follows the RAGAS pre-chunked-data workflow and writes:

```text
eval/ragas_testset.csv
eval/ragas_testset.jsonl
```

The RAGAS generator defaults to Ollama so testset generation can run locally
without consuming Groq or Gemini quota. If the model stops early, increase
`--max-output-tokens` or reduce `--max-chunks`. Local Ollama generation is
slower, but `--max-workers 1` is more reliable for structured RAGAS outputs.
The script uses fixed engineering personas so small local models do not need to
generate personas before creating test questions. It also uses a deterministic
single-hop scenario builder and deterministic reference-answer builder to avoid
local-model structured-output parsing errors.

For a simpler custom draft generator, run:

```powershell
python scripts/generate_eval_dataset.py --max-chunks 20 --questions-per-chunk 2
```

This writes:

```text
eval/synthetic_eval.csv
eval/synthetic_eval.jsonl
```

Review the generated `reference_answer` and `source_quote` fields before using
them as ground truth for RAGAS or any formal evaluation.

## Notes and Limits

- The assistant does not answer from general knowledge.
- Answers depend on the text extracted from your PDFs.
- Scanned image-only PDFs may require OCR before ingestion.
- Re-indexing replaces the existing local vector database.
