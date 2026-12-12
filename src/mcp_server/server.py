"""FastMCP server exposing GraphRAG fault-diagnosis tools."""

from __future__ import annotations

from typing import Any

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # pragma: no cover - fallback for mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

from src.config import get_settings
from src.knowledge.graph_store import BaseGraphStore, get_graph_store
from src.knowledge.vector_store import FaultVectorStore

mcp = MCPServer("industrial-fault-graphrag")

_graph_store: BaseGraphStore | None = None
_vector_store: FaultVectorStore | None = None
_cached_key: tuple[str, str] | None = None


def reset_stores() -> None:
    """Clear cached store singletons (useful when settings/data_mode change)."""
    global _graph_store, _vector_store, _cached_key
    _graph_store = None
    _vector_store = None
    _cached_key = None


def get_stores() -> tuple[BaseGraphStore, FaultVectorStore]:
    """Return lazily initialized GraphStore and FaultVectorStore singletons."""
    global _graph_store, _vector_store, _cached_key
    settings = get_settings()
    key = (settings.graph_backend, settings.data_mode)
    if _graph_store is None or _vector_store is None or _cached_key != key:
        _graph_store = get_graph_store(settings)
        _vector_store = FaultVectorStore(
            persist_dir=settings.chroma_persist_dir,
            embedding_model=settings.embedding_model,
            collection_prefix=settings.data_mode,
        )
        if _vector_store.count() == 0 and settings.cases_path.exists():
            _vector_store.build_index(settings.cases_path, reset=False)
        _cached_key = key
    return _graph_store, _vector_store


@mcp.tool()
def query_device_faults(device: str, fuzzy: bool = True) -> list[dict[str, str]]:
    """Query fault phenomena associated with a given device or component."""
    graph_store, _ = get_stores()
    return graph_store.query_device_faults(device=device, fuzzy=fuzzy)


@mcp.tool()
def query_fault_devices(fault: str, fuzzy: bool = True) -> list[dict[str, str]]:
    """Reverse-lookup devices associated with a given fault phenomenon."""
    graph_store, _ = get_stores()
    return graph_store.query_fault_devices(fault=fault, fuzzy=fuzzy)


@mcp.tool()
def verify_fault_relation(device: str, fault: str) -> dict[str, Any]:
    """Verify whether a specific (device -> fault) edge exists in the knowledge graph."""
    graph_store, _ = get_stores()
    return graph_store.verify_fault_relation(device=device, fault=fault)


@mcp.tool()
def search_fault_cases(query: str, top_k: int = 5, min_score: float = 0.58) -> list[dict[str, Any]]:
    """Semantic search over raw fault case descriptions using ChromaDB."""
    _, vector_store = get_stores()
    return vector_store.search(query=query, top_k=top_k, min_score=min_score)


OPENAI_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "query_device_faults",
            "description": "查询知识图谱中某设备或部件关联的故障现象，支持模糊匹配。",
            "parameters": {
                "type": "object",
                "properties": {
                    "device": {"type": "string", "description": "设备或部件名称，如 发动机、火花塞"},
                    "fuzzy": {"type": "boolean", "description": "是否启用模糊匹配", "default": True},
                },
                "required": ["device"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_fault_devices",
            "description": "根据故障现象在知识图谱中反向排查可能出问题的设备或部件。",
            "parameters": {
                "type": "object",
                "properties": {
                    "fault": {"type": "string", "description": "故障现象描述，如 积碳、异响、油温过高"},
                    "fuzzy": {"type": "boolean", "description": "是否启用模糊匹配", "default": True},
                },
                "required": ["fault"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_fault_relation",
            "description": "交叉核验知识图谱中是否存在 (设备 -> 故障现象) 的精确关系，防止幻觉。",
            "parameters": {
                "type": "object",
                "properties": {
                    "device": {"type": "string", "description": "设备名称"},
                    "fault": {"type": "string", "description": "故障现象"},
                },
                "required": ["device", "fault"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_fault_cases",
            "description": "对原始工业/汽车故障案例文本库进行语义检索，适合处理口语化或复合故障描述。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "故障现象或问题描述"},
                    "top_k": {"type": "integer", "description": "返回最相似的案例数量", "default": 4},
                },
                "required": ["query"],
            },
        },
    },
]

_TOOL_DISPATCH = {
    "query_device_faults": query_device_faults,
    "query_fault_devices": query_fault_devices,
    "verify_fault_relation": verify_fault_relation,
    "search_fault_cases": search_fault_cases,
}


def execute_tool(name: str, arguments: dict[str, Any]) -> Any:
    """Execute one of the registered MCP tools by name."""
    fn = _TOOL_DISPATCH.get(name)
    if fn is None:
        return {"error": f"Unknown tool: {name}"}
    try:
        return fn(**arguments)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


if __name__ == "__main__":
    mcp.run()
