"""Generate a RAGAS testset from the existing indexed Chroma chunks.

This follows the RAGAS pre-chunked-data flow:
indexed chunks -> RAGAS knowledge graph transforms -> scenario generation -> testset.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import types
import warnings
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def patch_ragas_optional_vertex_imports() -> None:
    """Patch optional Vertex AI imports that RAGAS imports even when unused."""
    chat_module_name = "langchain_community.chat_models.vertexai"
    llms_module_name = "langchain_community.llms"

    if chat_module_name not in sys.modules:
        chat_module = types.ModuleType(chat_module_name)

        class ChatVertexAI:  # pragma: no cover - only satisfies optional import
            pass

        chat_module.ChatVertexAI = ChatVertexAI
        sys.modules[chat_module_name] = chat_module

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="`langchain-community` is being sunset.*",
                category=DeprecationWarning,
            )
            import langchain_community.llms as llms_module
    except Exception:
        llms_module = types.ModuleType(llms_module_name)
        sys.modules[llms_module_name] = llms_module

    if not hasattr(llms_module, "VertexAI"):

        class VertexAI:  # pragma: no cover - only satisfies optional import
            pass

        llms_module.VertexAI = VertexAI


patch_ragas_optional_vertex_imports()

from config import (  # noqa: E402
    CHROMA_COLLECTION_NAME,
    DB_DIR,
    create_chat_model,
    create_embeddings,
    get_chat_model,
    get_ollama_base_url,
    get_ollama_num_ctx,
)
from ragas.dataset_schema import SingleTurnSample  # noqa: E402
from langchain_chroma import Chroma  # noqa: E402
from langchain_core.documents import Document  # noqa: E402
from ragas import RunConfig  # noqa: E402
from ragas.testset import TestsetGenerator  # noqa: E402
from ragas.testset.persona import Persona  # noqa: E402
from ragas.testset.synthesizers.single_hop.specific import (  # noqa: E402
    SingleHopSpecificQuerySynthesizer,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a RAGAS synthetic testset from indexed Chroma chunks."
    )
    parser.add_argument("--testset-size", type=int, default=20)
    parser.add_argument("--max-chunks", type=int, default=40)
    parser.add_argument("--min-chars", type=int, default=500)
    parser.add_argument(
        "--provider",
        default="ollama",
        help="Chat provider for RAGAS generation. Defaults to ollama to avoid API quotas.",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=4096,
        help="Maximum tokens the generation model may return for RAGAS internal prompts.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Parallel RAGAS workers. Keep this at 1 for small local Ollama models.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Timeout in seconds for each RAGAS model operation.",
    )
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "eval"))
    parser.add_argument("--prefix", default="ragas_testset")
    return parser.parse_args()


def load_chunks(max_chunks: int, min_chars: int) -> list[Document]:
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

    chunks: list[Document] = []
    for text, metadata in zip(raw.get("documents") or [], raw.get("metadatas") or []):
        cleaned_text = " ".join((text or "").split())
        if len(cleaned_text) < min_chars:
            continue
        chunks.append(Document(page_content=cleaned_text, metadata=metadata or {}))
        if len(chunks) >= max_chunks:
            break

    if not chunks:
        raise RuntimeError("No sufficiently long chunks were found.")
    return chunks


def normalize_value(value: Any) -> str:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return "" if value is None else str(value)


def write_outputs(rows: list[dict[str, Any]], output_dir: Path, prefix: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{prefix}.csv"
    jsonl_path = output_dir / f"{prefix}.jsonl"

    fieldnames = sorted({key for row in rows for key in row.keys()})
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: normalize_value(row.get(key)) for key in fieldnames})

    with jsonl_path.open("w", encoding="utf-8") as jsonl_file:
        for row in rows:
            jsonl_file.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} RAGAS samples:")
    print(f"  {csv_path}")
    print(f"  {jsonl_path}")


def create_ragas_chat_model(provider: str, max_output_tokens: int):
    """Create a generation model tuned for RAGAS structured output."""
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=get_chat_model(provider),
            base_url=get_ollama_base_url(),
            num_ctx=get_ollama_num_ctx(),
            num_predict=max_output_tokens,
            temperature=0.0,
            format="json",
        )

    return create_chat_model(
        provider=provider,
        temperature=0.0,
        max_output_tokens=max_output_tokens,
    )


def default_engineering_personas() -> list[Persona]:
    """Use fixed personas so local models do not need to generate them."""
    return [
        Persona(
            name="Project Engineer",
            role_description=(
                "Reviews engineering specifications to answer technical project "
                "requirements, design constraints, and implementation details."
            ),
        ),
        Persona(
            name="QA QC Inspector",
            role_description=(
                "Checks specification clauses for inspection, testing, acceptance "
                "criteria, documentation, and compliance requirements."
            ),
        ),
        Persona(
            name="Procurement Engineer",
            role_description=(
                "Uses specifications to identify material requirements, equipment "
                "requirements, vendor obligations, and purchase constraints."
            ),
        ),
    ]


class EngineeringSingleHopSynthesizer(SingleHopSpecificQuerySynthesizer):
    """Single-hop RAGAS synthesizer with deterministic local-model-safe steps."""

    @staticmethod
    def _reference_excerpt(context: str, term: str, max_chars: int = 1200) -> str:
        sentences = [part.strip() for part in context.replace("\n", " ").split(".")]
        matching = [
            sentence for sentence in sentences if term.lower() in sentence.lower()
        ]
        if matching:
            excerpt = ". ".join(matching[:4]).strip()
        else:
            excerpt = context.strip()

        excerpt = " ".join(excerpt.split())
        if len(excerpt) <= max_chars:
            return excerpt
        return excerpt[:max_chars].rsplit(" ", 1)[0].strip()

    async def _generate_scenarios(
        self,
        n: int,
        knowledge_graph,
        persona_list: list[Persona],
        callbacks,
    ):
        nodes = self.get_node_clusters(knowledge_graph)
        if not nodes:
            raise ValueError("No nodes found with the `entities` property.")

        samples_per_node = max(1, math.ceil(n / len(nodes)))
        scenarios = []
        for node in nodes:
            if len(scenarios) >= n:
                break

            themes = self._extract_themes_from_items(
                node.properties.get(self.property_name, [])
            )
            if not themes:
                continue

            persona_concepts = {persona.name: themes for persona in persona_list}
            base_scenarios = self.prepare_combinations(
                node,
                themes,
                personas=persona_list,
                persona_concepts=persona_concepts,
            )
            scenarios.extend(self.sample_combinations(base_scenarios, samples_per_node))

        return scenarios[:n]

    async def _generate_sample(self, scenario, callbacks) -> SingleTurnSample:
        reference_context = scenario.nodes[0].properties.get("page_content", "")
        term = getattr(scenario, "term", "the relevant requirement")
        reference = self._reference_excerpt(reference_context, term)

        return SingleTurnSample(
            user_input=f"What does the specification state about {term}?",
            reference=reference,
            reference_contexts=[reference_context],
            persona_name=getattr(scenario.persona, "name", None),
            query_style=getattr(scenario.style, "name", None),
            query_length=getattr(scenario.length, "name", None),
        )


def main() -> None:
    args = parse_args()
    chunks = load_chunks(args.max_chunks, args.min_chars)
    print(f"Loaded {len(chunks)} indexed chunks for RAGAS generation.")

    llm = create_ragas_chat_model(args.provider, args.max_output_tokens)
    embeddings = create_embeddings()
    generator = TestsetGenerator.from_langchain(
        llm=llm,
        embedding_model=embeddings,
        llm_context=(
            "Generate evaluation questions for an engineering specifications "
            "RAG assistant. Questions must be answerable from project specification chunks."
        ),
    )
    generator.persona_list = default_engineering_personas()
    query_distribution = [
        (
            EngineeringSingleHopSynthesizer(
                llm=generator.llm,
                llm_context=generator.llm_context,
            ),
            1.0,
        )
    ]
    testset = generator.generate_with_chunks(
        chunks=chunks,
        testset_size=args.testset_size,
        query_distribution=query_distribution,
        run_config=RunConfig(
            timeout=args.timeout,
            max_workers=args.max_workers,
            max_retries=3,
        ),
        raise_exceptions=True,
    )
    rows = testset.to_list()
    if not rows:
        raise RuntimeError("RAGAS did not generate any samples.")
    write_outputs(rows, Path(args.output_dir), args.prefix)


if __name__ == "__main__":
    main()
