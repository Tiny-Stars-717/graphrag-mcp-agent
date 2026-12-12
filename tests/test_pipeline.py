"""Integration tests for VectorStore, MCP tools, live Neo4j AuraDB, and LangGraph Agent."""

from __future__ import annotations

from src.agent.graph_agent import FaultDiagnosisAgent
from src.config import get_settings
from src.knowledge.graph_store import Neo4jGraphStore
from src.knowledge.vector_store import FaultVectorStore
from src.mcp_server.server import execute_tool, reset_stores


def test_vector_store_build_and_search(tmp_path) -> None:
    settings = get_settings()
    vs = FaultVectorStore(
        persist_dir=tmp_path / "chroma_test",
        embedding_model=settings.embedding_model,
        collection_prefix="test",
    )
    count = vs.build_index(settings.cases_path, reset=True)
    assert count >= 5
    hits = vs.search("冷启动发动机异响火花塞积碳", top_k=3)
    assert len(hits) >= 1
    assert any("发动机" in h["text"] or "火花塞" in h["text"] for h in hits)


def test_mcp_execute_tools() -> None:
    reset_stores()
    faults = execute_tool("query_device_faults", {"device": "发动机"})
    assert isinstance(faults, list) and len(faults) >= 1

    devices = execute_tool("query_fault_devices", {"fault": "积碳"})
    assert isinstance(devices, list) and len(devices) >= 1

    verify = execute_tool("verify_fault_relation", {"device": "发动机", "fault": faults[0]["fault"]})
    assert verify["exists"] is True

    cases = execute_tool("search_fault_cases", {"query": "发动机异响", "top_k": 2, "min_score": 0.0})
    assert isinstance(cases, list) and len(cases) >= 1


def test_neo4j_auradb_live_connection() -> None:
    settings = get_settings()
    if settings.graph_backend != "neo4j":
        return
    store = Neo4jGraphStore(
        uri=settings.neo4j_uri,
        username=settings.neo4j_username,
        password=settings.neo4j_password,
        database=settings.neo4j_database,
    )
    assert store.ping() is True
    stats = store.stats()
    assert stats["nodes"] >= 1 and stats["edges"] >= 1


def test_graph_agent_answer_and_refusal() -> None:
    agent = FaultDiagnosisAgent()

    ans_resp = agent.run("火花塞会出现什么故障？")
    assert len(ans_resp.tool_calls) >= 1
    assert not ans_resp.refused
    assert any(k in ans_resp.answer for k in ("积碳", "积炭", "点火", "工作不良"))

    ref_resp = agent.run("车载HUD抬头显示投影偏色在图谱里对应什么部件？")
    assert len(ref_resp.tool_calls) >= 1
    assert ref_resp.refused is True
