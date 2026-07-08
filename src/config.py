"""Shared configuration for the Engineering Specifications RAG app."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = PROJECT_ROOT / "docs"
DB_DIR = PROJECT_ROOT / "db"
CHROMA_COLLECTION_NAME = "engineering_specifications"

DEFAULT_LLM_PROVIDER = "ollama"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_CHAT_MODEL = "gpt-4o-mini"
DEFAULT_TEMPERATURE = 0.1
DEFAULT_MAX_OUTPUT_TOKENS = 2048
DEFAULT_OLLAMA_EMBEDDING_MODEL = "nomic-embed-text"
DEFAULT_OLLAMA_CHAT_MODEL = "gemma3:1b"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_NUM_CTX = 8192
DEFAULT_OLLAMA_INGEST_BATCH_SIZE = 8
DEFAULT_OLLAMA_INGEST_RETRIES = 3
DEFAULT_OLLAMA_INGEST_RETRY_DELAY_SECONDS = 10.0
DEFAULT_GEMINI_EMBEDDING_MODEL = "models/gemini-embedding-001"
DEFAULT_GEMINI_CHAT_MODEL = "gemini-2.5-flash-lite"
DEFAULT_GEMINI_INGEST_BATCH_SIZE = 80
DEFAULT_GEMINI_INGEST_BATCH_DELAY_SECONDS = 65.0
DEFAULT_GEMINI_RESUME_INDEX = True
DEFAULT_GROQ_CHAT_MODEL = "llama-3.1-8b-instant"
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_TOKEN_BUDGET = 5600
DEFAULT_GROQ_MAX_OUTPUT_TOKENS = 1024
VALID_CHAT_PROVIDERS = {"openai", "ollama", "gemini", "groq"}
VALID_EMBEDDING_PROVIDERS = {"openai", "ollama", "gemini"}

load_dotenv(PROJECT_ROOT / ".env")


def get_setting(name: str, default: str = "") -> str:
    """Read configuration from env vars, then Streamlit secrets when available."""
    value = os.getenv(name)
    if value is not None:
        return value

    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass

    return default


def get_llm_provider() -> str:
    """Return the selected LLM provider."""
    provider = get_setting("LLM_PROVIDER", DEFAULT_LLM_PROVIDER).strip().lower()
    if provider not in VALID_CHAT_PROVIDERS:
        raise RuntimeError("LLM_PROVIDER must be 'openai', 'ollama', 'gemini', or 'groq'.")
    return provider


def get_embedding_provider() -> str:
    """Return the provider used to create and query embeddings."""
    provider = get_setting("EMBEDDING_PROVIDER", get_llm_provider()).strip().lower()
    if provider not in VALID_EMBEDDING_PROVIDERS:
        raise RuntimeError(
            "EMBEDDING_PROVIDER must be 'openai', 'ollama', or 'gemini'."
        )
    return provider


def get_chat_provider() -> str:
    """Return the provider used to generate final answers."""
    provider = get_setting("CHAT_PROVIDER", get_llm_provider()).strip().lower()
    if provider not in VALID_CHAT_PROVIDERS:
        raise RuntimeError("CHAT_PROVIDER must be 'openai', 'ollama', 'gemini', or 'groq'.")
    return provider


def get_chat_fallback_provider() -> str:
    """Return the fallback answer provider, or an empty string if disabled."""
    provider = get_setting("CHAT_FALLBACK_PROVIDER", "").strip().lower()
    if not provider:
        return ""
    if provider not in VALID_CHAT_PROVIDERS:
        raise RuntimeError(
            "CHAT_FALLBACK_PROVIDER must be 'openai', 'ollama', 'gemini', 'groq', or empty."
        )
    return provider


def get_openai_api_key() -> str:
    """Return the configured OpenAI API key or raise a helpful error."""
    api_key = get_setting("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to a .env file or your shell environment."
        )
    return api_key


def get_google_api_key() -> str:
    """Return the configured Google Gemini API key or raise a helpful error."""
    api_key = get_setting("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Add it to a .env file or your shell environment."
        )
    return api_key


def get_groq_api_key() -> str:
    """Return the configured Groq API key or raise a helpful error."""
    api_key = get_setting("GROQ_API_KEY", "").strip()
    if not api_key or api_key.startswith("your_"):
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to a .env file or your shell environment."
        )
    return api_key


def get_embedding_model() -> str:
    provider = get_embedding_provider()
    if provider == "ollama":
        return get_setting("OLLAMA_EMBEDDING_MODEL", DEFAULT_OLLAMA_EMBEDDING_MODEL).strip()
    if provider == "gemini":
        return get_setting("GEMINI_EMBEDDING_MODEL", DEFAULT_GEMINI_EMBEDDING_MODEL).strip()
    return get_setting("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()


def get_chat_model(provider: str | None = None) -> str:
    provider = get_chat_provider() if provider is None else provider
    if provider == "ollama":
        return get_setting("OLLAMA_CHAT_MODEL", DEFAULT_OLLAMA_CHAT_MODEL).strip()
    if provider == "gemini":
        return get_setting("GEMINI_CHAT_MODEL", DEFAULT_GEMINI_CHAT_MODEL).strip()
    if provider == "groq":
        return get_setting("GROQ_CHAT_MODEL", DEFAULT_GROQ_CHAT_MODEL).strip()
    return get_setting("CHAT_MODEL", DEFAULT_CHAT_MODEL).strip()


def get_temperature() -> float:
    raw_value = get_setting("TEMPERATURE", str(DEFAULT_TEMPERATURE))
    return max(0.0, min(1.0, float(raw_value)))


def get_max_output_tokens() -> int:
    raw_value = get_setting("MAX_OUTPUT_TOKENS", str(DEFAULT_MAX_OUTPUT_TOKENS))
    return max(256, int(raw_value))


def get_ollama_base_url() -> str:
    return get_setting("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).strip()


def get_groq_base_url() -> str:
    return get_setting("GROQ_BASE_URL", DEFAULT_GROQ_BASE_URL).strip()


def get_groq_token_budget() -> int:
    raw_value = get_setting("GROQ_TOKEN_BUDGET", str(DEFAULT_GROQ_TOKEN_BUDGET))
    return max(1000, int(raw_value))


def get_groq_max_output_tokens() -> int:
    raw_value = get_setting(
        "GROQ_MAX_OUTPUT_TOKENS",
        str(DEFAULT_GROQ_MAX_OUTPUT_TOKENS),
    )
    return max(256, int(raw_value))


def get_ollama_num_ctx() -> int:
    raw_value = get_setting("OLLAMA_NUM_CTX", str(DEFAULT_OLLAMA_NUM_CTX))
    return max(2048, int(raw_value))


def get_ollama_ingest_batch_size() -> int:
    raw_value = get_setting("OLLAMA_INGEST_BATCH_SIZE", str(DEFAULT_OLLAMA_INGEST_BATCH_SIZE))
    return max(1, int(raw_value))


def get_ollama_ingest_retries() -> int:
    raw_value = get_setting("OLLAMA_INGEST_RETRIES", str(DEFAULT_OLLAMA_INGEST_RETRIES))
    return max(0, int(raw_value))


def get_ollama_ingest_retry_delay_seconds() -> float:
    raw_value = get_setting(
        "OLLAMA_INGEST_RETRY_DELAY_SECONDS",
        str(DEFAULT_OLLAMA_INGEST_RETRY_DELAY_SECONDS),
    )
    return max(0.0, float(raw_value))


def get_gemini_ingest_batch_size() -> int:
    raw_value = get_setting("GEMINI_INGEST_BATCH_SIZE", str(DEFAULT_GEMINI_INGEST_BATCH_SIZE))
    return max(1, int(raw_value))


def get_gemini_ingest_batch_delay_seconds() -> float:
    raw_value = get_setting(
        "GEMINI_INGEST_BATCH_DELAY_SECONDS",
        str(DEFAULT_GEMINI_INGEST_BATCH_DELAY_SECONDS),
    )
    return max(0.0, float(raw_value))


def get_gemini_resume_index() -> bool:
    raw_value = get_setting("GEMINI_RESUME_INDEX", str(DEFAULT_GEMINI_RESUME_INDEX))
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


def create_embeddings():
    """Create the configured embedding model."""
    provider = get_embedding_provider()
    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            model=get_embedding_model(),
            base_url=get_ollama_base_url(),
        )
    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        get_google_api_key()
        return GoogleGenerativeAIEmbeddings(model=get_embedding_model())

    from langchain_openai import OpenAIEmbeddings

    get_openai_api_key()
    return OpenAIEmbeddings(model=get_embedding_model())


def create_chat_model(
    temperature: float | None = None,
    provider: str | None = None,
    max_output_tokens: int | None = None,
):
    """Create the configured chat model."""
    provider = get_chat_provider() if provider is None else provider
    model_temperature = get_temperature() if temperature is None else temperature
    output_tokens = get_max_output_tokens() if max_output_tokens is None else max_output_tokens
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=get_chat_model(provider),
            base_url=get_ollama_base_url(),
            num_ctx=get_ollama_num_ctx(),
            num_predict=output_tokens,
            temperature=model_temperature,
        )
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        get_google_api_key()
        return ChatGoogleGenerativeAI(
            model=get_chat_model(provider),
            max_output_tokens=output_tokens,
            temperature=model_temperature,
        )
    if provider == "groq":
        from langchain_openai import ChatOpenAI

        output_tokens = min(output_tokens, get_groq_max_output_tokens())
        return ChatOpenAI(
            model=get_chat_model(provider),
            api_key=get_groq_api_key(),
            base_url=get_groq_base_url(),
            max_tokens=output_tokens,
            temperature=model_temperature,
        )

    from langchain_openai import ChatOpenAI

    get_openai_api_key()
    return ChatOpenAI(
        model=get_chat_model(provider),
        max_tokens=output_tokens,
        temperature=model_temperature,
    )


def ensure_project_dirs() -> None:
    """Create local runtime directories if they do not already exist."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    DB_DIR.mkdir(parents=True, exist_ok=True)
