"""Generate a draft RAG evaluation dataset from indexed specification chunks.

The generated dataset is a starting point for professional evaluation. Review
and edit the generated reference answers before treating them as ground truth.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import (  # noqa: E402
    CHROMA_COLLECTION_NAME,
    DB_DIR,
    create_chat_model,
    create_embeddings,
    get_chat_provider,
)
from langchain_chroma import Chroma  # noqa: E402
from langchain_core.prompts import ChatPromptTemplate  # noqa: E402


GENERATION_PROMPT = """You are creating a professional RAG evaluation dataset for engineering specifications.

Use ONLY the specification excerpt below. Do not use outside knowledge.
Generate {questions_per_chunk} useful evaluation test cases that can be answered from this excerpt.

Create questions that test retrieval and answer quality. Prefer questions about:
- explicit requirements
- values, units, limits, standards, or codes
- responsibilities
- inclusions and exclusions
- tests, inspection, documentation, or deliverables
- conditions, exceptions, or applicability

Return ONLY valid JSON. Do not wrap it in Markdown.

JSON schema:
[
  {{
    "question": "specific engineering question",
    "reference_answer": "answer fully supported by the excerpt",
    "question_type": "direct_requirement | value_lookup | responsibility | condition_exception | documentation | applicability",
    "difficulty": "easy | medium | hard",
    "source_quote": "short exact supporting quote from the excerpt"
  }}
]

Source:
{source}

Excerpt:
{excerpt}
"""


@dataclass
class ChunkRecord:
    text: str
    source: str
    page: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate draft synthetic RAG evaluation questions from indexed chunks."
    )
    parser.add_argument("--max-chunks", type=int, default=20)
    parser.add_argument("--questions-per-chunk", type=int, default=2)
    parser.add_argument("--min-chars", type=int, default=500)
    parser.add_argument("--provider", default=None, help="Override chat provider, e.g. groq or ollama.")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "eval"))
    parser.add_argument("--prefix", default="synthetic_eval")
    return parser.parse_args()


def load_indexed_chunks(max_chunks: int, min_chars: int) -> list[ChunkRecord]:
    if not DB_DIR.exists() or not any(DB_DIR.iterdir()):
        raise RuntimeError("Vector database is empty. Run: python src/ingest.py")

    vector_store = Chroma(
        collection_name=CHROMA_COLLECTION_NAME,
        embedding_function=create_embeddings(),
        persist_directory=str(DB_DIR),
    )
    raw = vector_store._collection.get(
        include=["documents", "metadatas"],
        limit=max(max_chunks * 4, max_chunks),
    )

    records: list[ChunkRecord] = []
    documents = raw.get("documents") or []
    metadatas = raw.get("metadatas") or []
    for text, metadata in zip(documents, metadatas):
        cleaned_text = " ".join((text or "").split())
        if len(cleaned_text) < min_chars:
            continue
        source = str(metadata.get("file_name") or metadata.get("source") or "Unknown file")
        page = str(metadata.get("page") or "Unknown page")
        records.append(ChunkRecord(text=cleaned_text, source=source, page=page))
        if len(records) >= max_chunks:
            break

    if not records:
        raise RuntimeError("No sufficiently long indexed chunks were found.")
    return records


def extract_json_array(text: str) -> list[dict[str, Any]]:
    cleaned = text.strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\[[\s\S]*\]", cleaned)
        if not match:
            raise
        parsed = json.loads(match.group(0))

    if not isinstance(parsed, list):
        raise ValueError("Model response was not a JSON array.")
    return [item for item in parsed if isinstance(item, dict)]


def generate_cases(
    chunks: list[ChunkRecord],
    *,
    questions_per_chunk: int,
    provider: str | None,
) -> list[dict[str, str]]:
    llm = create_chat_model(
        temperature=0.1,
        provider=provider,
        max_output_tokens=1200,
    )
    prompt = ChatPromptTemplate.from_template(GENERATION_PROMPT)
    chain = prompt | llm

    rows: list[dict[str, str]] = []
    for chunk_index, chunk in enumerate(chunks, start=1):
        source = f"{chunk.source}, page {chunk.page}"
        print(f"Generating from chunk {chunk_index}/{len(chunks)}: {source}")
        response = chain.invoke(
            {
                "questions_per_chunk": questions_per_chunk,
                "source": source,
                "excerpt": chunk.text[:5000],
            }
        )
        try:
            cases = extract_json_array(response.content)
        except Exception as exc:
            print(f"  Skipped chunk: could not parse model JSON ({exc})")
            continue

        for case in cases:
            question = str(case.get("question", "")).strip()
            reference_answer = str(case.get("reference_answer", "")).strip()
            if not question or not reference_answer:
                continue
            rows.append(
                {
                    "id": f"eval_{len(rows) + 1:04d}",
                    "question": question,
                    "reference_answer": reference_answer,
                    "reference_source": source,
                    "question_type": str(case.get("question_type", "")).strip(),
                    "difficulty": str(case.get("difficulty", "")).strip(),
                    "source_quote": str(case.get("source_quote", "")).strip(),
                    "reference_context": chunk.text,
                    "review_status": "needs_review",
                }
            )
    return rows


def write_outputs(rows: list[dict[str, str]], output_dir: Path, prefix: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{prefix}.csv"
    jsonl_path = output_dir / f"{prefix}.jsonl"

    fieldnames = [
        "id",
        "question",
        "reference_answer",
        "reference_source",
        "question_type",
        "difficulty",
        "source_quote",
        "reference_context",
        "review_status",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with jsonl_path.open("w", encoding="utf-8") as jsonl_file:
        for row in rows:
            jsonl_file.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} draft eval cases:")
    print(f"  {csv_path}")
    print(f"  {jsonl_path}")


def main() -> None:
    args = parse_args()
    provider = args.provider or get_chat_provider()
    print(f"Using chat provider: {provider}")
    chunks = load_indexed_chunks(args.max_chunks, args.min_chars)
    rows = generate_cases(
        chunks,
        questions_per_chunk=args.questions_per_chunk,
        provider=provider,
    )
    if not rows:
        raise RuntimeError("No eval cases were generated.")
    write_outputs(rows, Path(args.output_dir), args.prefix)
    print("Review the generated answers before using them as evaluation ground truth.")


if __name__ == "__main__":
    main()
