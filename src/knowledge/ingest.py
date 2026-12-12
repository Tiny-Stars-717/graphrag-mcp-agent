"""CLI script to ingest knowledge graph triples and build the ChromaDB vector index."""

from __future__ import annotations

import argparse

from src.config import get_settings
from src.knowledge.graph_store import Neo4jGraphStore, get_graph_store
from src.knowledge.vector_store import FaultVectorStore


def run_ingest(reset: bool = False) -> dict[str, int]:
    settings = get_settings()
    graph_store = get_graph_store(settings)

    if isinstance(graph_store, Neo4jGraphStore):
        imported = graph_store.import_triples(settings.triples_path, reset=reset)
        print(f"[Graph] Imported {imported} unique triples into Neo4j ({settings.neo4j_database}).")
    else:
        print(f"[Graph] Loaded NetworkX graph from {settings.triples_path}.")

    g_stats = graph_store.stats()
    print(f"[Graph] Stats: nodes={g_stats['nodes']}, edges={g_stats['edges']}")

    vector_store = FaultVectorStore(
        persist_dir=settings.chroma_persist_dir,
        embedding_model=settings.embedding_model,
        collection_prefix=settings.data_mode,
    )
    if reset or vector_store.count() == 0:
        indexed = vector_store.build_index(settings.cases_path, reset=reset)
        print(f"[Vector] Indexed {indexed} fault cases into ChromaDB ({vector_store.collection_name}).")
    else:
        print(f"[Vector] Existing ChromaDB collection already has {vector_store.count()} cases.")

    return {
        "nodes": g_stats["nodes"],
        "edges": g_stats["edges"],
        "vector_docs": vector_store.count(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Graph & Vector knowledge bases.")
    parser.add_argument("--reset", action="store_true", help="Clear and rebuild Graph/Vector stores.")
    args = parser.parse_args()
    run_ingest(reset=args.reset)


if __name__ == "__main__":
    main()
