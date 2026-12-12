"""Vector knowledge store backed by ChromaDB and SentenceTransformers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def _configure_resource_limits() -> str:
    """Reserve >=20% CPU and GPU headroom to prevent system lag."""
    import torch

    cpu_total = os.cpu_count() or 4
    torch.set_num_threads(max(1, int(cpu_total * 0.7)))

    if torch.cuda.is_available():
        try:
            torch.cuda.set_per_process_memory_fraction(0.75, device=0)
        except Exception:
            pass
        return "cuda"
    return "cpu"


def load_cases(cases_path: Path) -> list[dict[str, Any]]:
    """Load fault case records from either JSON array or JSONL file."""
    if not cases_path.exists():
        raise FileNotFoundError(f"Cases file not found: {cases_path}")

    raw_text = cases_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    if raw_text.startswith("["):
        data = json.loads(raw_text)
        return [item for item in data if isinstance(item, dict)]

    records: list[dict[str, Any]] = []
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        records.append(json.loads(line))
    return records


class FaultVectorStore:
    """Semantic retriever for raw industrial/automotive fault case descriptions."""

    def __init__(
        self,
        persist_dir: Path,
        embedding_model: str = "BAAI/bge-small-zh-v1.5",
        collection_prefix: str = "sample",
    ) -> None:
        import chromadb

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_model_name = embedding_model
        self.collection_name = f"{collection_prefix}_fault_cases"

        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedder: Any = None

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            device = _configure_resource_limits()
            self._embedder = SentenceTransformer(self.embedding_model_name, device=device)
        return self._embedder

    def count(self) -> int:
        return self._collection.count()

    def build_index(self, cases_path: Path, reset: bool = False, batch_size: int = 32) -> int:
        """Load fault texts from JSON/JSONL and index them into ChromaDB."""
        if reset:
            try:
                self._client.delete_collection(self.collection_name)
            except Exception:
                pass
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )

        records = load_cases(cases_path)
        docs: list[str] = []
        ids: list[str] = []
        metadatas: list[dict[str, str]] = []

        for idx, item in enumerate(records):
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            case_id = str(item.get("ID") or f"CASE_{idx:04d}")
            entities: list[str] = []
            for spo in item.get("spo_list", []):
                h_name = str((spo.get("h") or {}).get("name", "")).strip()
                t_name = str((spo.get("t") or {}).get("name", "")).strip()
                if h_name and h_name not in entities:
                    entities.append(h_name)
                if t_name and t_name not in entities:
                    entities.append(t_name)

            docs.append(text)
            ids.append(case_id)
            metadatas.append({"case_id": case_id, "entities": ",".join(entities)})

        if not docs:
            return 0

        embedder = self._get_embedder()
        for start in range(0, len(docs), batch_size):
            end = start + batch_size
            batch_docs = docs[start:end]
            embeddings = embedder.encode(
                batch_docs,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).tolist()
            self._collection.upsert(
                ids=ids[start:end],
                documents=batch_docs,
                embeddings=embeddings,
                metadatas=metadatas[start:end],
            )
        return len(docs)

    def search(self, query: str, top_k: int = 5, min_score: float = 0.0) -> list[dict[str, Any]]:
        """Retrieve top-k semantically similar fault cases above `min_score`."""
        if not query.strip() or self._collection.count() == 0:
            return []

        embedder = self._get_embedder()
        query_emb = embedder.encode(
            [query.strip()],
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        k = min(top_k, self._collection.count())
        res = self._collection.query(
            query_embeddings=query_emb,
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        results: list[dict[str, Any]] = []
        for doc, meta, dist in zip(docs, metas, dists):
            score = round(max(0.0, 1.0 - float(dist)), 4)
            if score < min_score:
                continue
            entities_raw = (meta or {}).get("entities", "")
            entities = [e for e in entities_raw.split(",") if e]
            results.append(
                {
                    "case_id": (meta or {}).get("case_id", ""),
                    "text": doc,
                    "entities": entities,
                    "score": score,
                }
            )
        return results
