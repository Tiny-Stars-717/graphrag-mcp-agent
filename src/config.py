"""Project configuration loaded from .env and environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Keep HuggingFace / SentenceTransformers cache on D: drive if not already set.
os.environ.setdefault("HF_HOME", r"D:\app\anaconda\pkgs\hf_cache")


@dataclass(frozen=True)
class Settings:
    """Centralized runtime settings for GraphRAG + MCP Agent."""

    data_mode: str
    graph_backend: str
    triples_path: Path
    cases_path: Path
    eval_path: Path
    chroma_persist_dir: Path
    embedding_model: str
    llm_api_key: str
    llm_base_url: str
    llm_model: str
    neo4j_uri: str
    neo4j_username: str
    neo4j_password: str
    neo4j_database: str


def get_settings() -> Settings:
    """Build and return the active Settings instance."""
    data_mode = os.getenv("DATA_MODE", "sample").strip().lower()
    if data_mode == "private":
        triples_path = PROJECT_ROOT / "data" / "private" / "triples.json"
        cases_path = PROJECT_ROOT / "data" / "private" / "train.json"
        eval_path = PROJECT_ROOT / "data" / "private" / "eval_set.json"
    else:
        triples_path = PROJECT_ROOT / "data" / "sample" / "sample_triples.json"
        cases_path = PROJECT_ROOT / "data" / "sample" / "sample_cases.json"
        eval_path = PROJECT_ROOT / "data" / "sample" / "sample_eval.json"

    chroma_dir = Path(os.getenv("CHROMA_PERSIST_DIR", "chroma_db"))
    if not chroma_dir.is_absolute():
        chroma_dir = PROJECT_ROOT / chroma_dir

    return Settings(
        data_mode=data_mode,
        graph_backend=os.getenv("GRAPH_BACKEND", "networkx").strip().lower(),
        triples_path=triples_path,
        cases_path=cases_path,
        eval_path=eval_path,
        chroma_persist_dir=chroma_dir,
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"),
        llm_api_key=os.getenv("LLM_API_KEY", ""),
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.siliconflow.cn/v1"),
        llm_model=os.getenv("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
        neo4j_uri=os.getenv("NEO4J_URI", ""),
        neo4j_username=os.getenv("NEO4J_USERNAME", "neo4j"),
        neo4j_password=os.getenv("NEO4J_PASSWORD", ""),
        neo4j_database=os.getenv("NEO4J_DATABASE", "neo4j"),
    )
