"""Smoke tests verifying config, sample datasets, NetworkX graph queries, and core imports."""

from __future__ import annotations

import json

from src.config import PROJECT_ROOT, get_settings
from src.knowledge.graph_store import NetworkXGraphStore


def test_core_imports() -> None:
    import chromadb  # noqa: F401
    import langgraph  # noqa: F401
    import mcp  # noqa: F401
    import neo4j  # noqa: F401
    import networkx  # noqa: F401
    import openai  # noqa: F401
    import pandas  # noqa: F401
    import pyvis  # noqa: F401
    import sentence_transformers  # noqa: F401
    import streamlit  # noqa: F401


def test_sample_data_files_exist_and_valid() -> None:
    sample_dir = PROJECT_ROOT / "data" / "sample"
    triples = json.loads((sample_dir / "sample_triples.json").read_text(encoding="utf-8"))
    cases = json.loads((sample_dir / "sample_cases.json").read_text(encoding="utf-8"))
    eval_items = json.loads((sample_dir / "sample_eval.json").read_text(encoding="utf-8"))

    assert len(triples) >= 15
    assert all({"h", "t", "relation"} <= item.keys() for item in triples)
    assert len(cases) >= 5
    assert len(eval_items) >= 10


def test_networkx_graph_store_queries() -> None:
    store = NetworkXGraphStore(PROJECT_ROOT / "data" / "sample" / "sample_triples.json")

    faults = store.query_device_faults("发动机")
    assert any(item["fault"] == "异响" for item in faults)

    devices = store.query_fault_devices("积碳")
    assert any(item["device"] == "火花塞" for item in devices)

    assert store.verify_fault_relation("散热器", "冷却液泄漏")["exists"] is True
    assert store.verify_fault_relation("散热器", "不存在的故障")["exists"] is False
