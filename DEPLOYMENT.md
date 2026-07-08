# Streamlit Deployment Notes

This project can be pushed to GitHub and deployed as a Streamlit app.

## What Not To Commit

The repository intentionally ignores:

- `.env`
- `.venv/`
- `docs/` PDF files
- `db/` Chroma database files
- `eval/` generated evaluation files
- `.streamlit/secrets.toml`

This keeps API keys, private engineering PDFs, and generated indexes out of GitHub.

## Streamlit Cloud Settings

Use this entry point:

```text
src/app.py
```

Add secrets in the Streamlit Cloud app settings. For a cloud deployment, use a
cloud embedding provider because Streamlit Cloud will not have your local Ollama
models.

Example cloud-friendly secrets:

```toml
LLM_PROVIDER = "gemini"
EMBEDDING_PROVIDER = "gemini"
CHAT_PROVIDER = "groq"
CHAT_FALLBACK_PROVIDER = ""
GROQ_API_KEY = "your_groq_key"
GOOGLE_API_KEY = "your_google_key"
GEMINI_EMBEDDING_MODEL = "models/gemini-embedding-001"
GROQ_CHAT_MODEL = "llama-3.1-8b-instant"
```

For local development, keep using `.env`.

## Important Deployment Limitation

Because private PDFs and the local Chroma database are ignored, a fresh
Streamlit Cloud deployment starts with no indexed documents. Use the sidebar PDF
uploader, then click **Upload and index PDFs** to build a session-local index.

The uploaded PDFs and Chroma index are stored on the running Streamlit instance,
not in GitHub. If the app restarts, upload and index the PDFs again unless you
later connect persistent external storage.
