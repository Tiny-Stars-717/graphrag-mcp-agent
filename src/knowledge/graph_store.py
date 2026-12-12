"""Graph knowledge store supporting local NetworkX and cloud Neo4j AuraDB."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import networkx as nx

from src.config import Settings, get_settings


class BaseGraphStore(ABC):
    """Unified interface for device-fault knowledge graph queries."""

    @abstractmethod
    def query_device_faults(self, device: str, fuzzy: bool = True) -> list[dict[str, str]]:
        """Return fault phenomena associated with a device name."""

    @abstractmethod
    def query_fault_devices(self, fault: str, fuzzy: bool = True) -> list[dict[str, str]]:
        """Return devices associated with a fault phenomenon."""

    @abstractmethod
    def verify_fault_relation(self, device: str, fault: str) -> dict[str, Any]:
        """Verify whether a specific (device -> fault) edge exists in the graph."""

    @abstractmethod
    def get_subgraph(self, entities: list[str], limit: int = 40) -> list[dict[str, str]]:
        """Return edges adjacent to any entity in `entities` for visualization."""

    @abstractmethod
    def stats(self) -> dict[str, int]:
        """Return basic graph statistics (`nodes`, `edges`)."""


class NetworkXGraphStore(BaseGraphStore):
    """Zero-dependency in-memory graph store backed by NetworkX and triples.json."""

    def __init__(self, triples_path: Path) -> None:
        self.triples_path = triples_path
        self.graph = nx.DiGraph()
        self._load_triples()

    def _load_triples(self) -> None:
        if not self.triples_path.exists():
            raise FileNotFoundError(f"Triples file not found: {self.triples_path}")

        with self.triples_path.open("r", encoding="utf-8") as f:
            triples = json.load(f)

        for item in triples:
            head = str(item.get("h", "")).strip()
            tail = str(item.get("t", "")).strip()
            relation = str(item.get("relation", "部件故障")).strip()
            if not head or not tail:
                continue
            self.graph.add_node(head, node_type="设备")
            self.graph.add_node(tail, node_type="现象")
            self.graph.add_edge(head, tail, relation=relation)

    def _match_nodes(self, query: str, node_type: str, fuzzy: bool) -> list[str]:
        target = query.strip()
        if not target:
            return []
        candidates = [
            n for n, attrs in self.graph.nodes(data=True)
            if attrs.get("node_type") == node_type
        ]
        exact = [n for n in candidates if n == target]
        if exact or not fuzzy:
            return exact
        return [n for n in candidates if target in n or n in target]

    def query_device_faults(self, device: str, fuzzy: bool = True) -> list[dict[str, str]]:
        matched_devices = self._match_nodes(device, "设备", fuzzy=fuzzy)
        results: list[dict[str, str]] = []
        for dev in matched_devices:
            for _, fault, data in self.graph.out_edges(dev, data=True):
                results.append(
                    {
                        "device": dev,
                        "relation": data.get("relation", "部件故障"),
                        "fault": fault,
                    }
                )
        return results[:50]

    def query_fault_devices(self, fault: str, fuzzy: bool = True) -> list[dict[str, str]]:
        matched_faults = self._match_nodes(fault, "现象", fuzzy=fuzzy)
        results: list[dict[str, str]] = []
        for flt in matched_faults:
            for dev, _, data in self.graph.in_edges(flt, data=True):
                results.append(
                    {
                        "device": dev,
                        "relation": data.get("relation", "部件故障"),
                        "fault": flt,
                    }
                )
        return results[:50]

    def verify_fault_relation(self, device: str, fault: str) -> dict[str, Any]:
        dev = device.strip()
        flt = fault.strip()
        exists = self.graph.has_edge(dev, flt)
        relation = self.graph.edges[dev, flt].get("relation", "部件故障") if exists else None
        return {
            "device": dev,
            "fault": flt,
            "exists": exists,
            "relation": relation,
        }

    def get_subgraph(self, entities: list[str], limit: int = 40) -> list[dict[str, str]]:
        targets = {e.strip() for e in entities if e and e.strip()}
        if not targets:
            return []
        edges: list[dict[str, str]] = []
        for u, v, data in self.graph.edges(data=True):
            if any(t in u or u in t or t in v or v in t for t in targets):
                edges.append(
                    {
                        "device": u,
                        "relation": data.get("relation", "部件故障"),
                        "fault": v,
                    }
                )
                if len(edges) >= limit:
                    break
        return edges

    def stats(self) -> dict[str, int]:
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
        }


class Neo4jGraphStore(BaseGraphStore):
    """Cloud Neo4j AuraDB graph store via official HTTPS Query API v2."""

    def __init__(self, uri: str, username: str, password: str, database: str = "neo4j") -> None:
        if not uri or not password:
            raise ValueError("NEO4J_URI and NEO4J_PASSWORD must be set for neo4j backend.")
        host = uri.strip()
        for prefix in ("neo4j+s://", "neo4j+ssc://", "bolt+s://", "bolt://", "https://", "http://"):
            if host.startswith(prefix):
                host = host[len(prefix):]
                break
        host = host.rstrip("/")
        self.database = database.strip() or "neo4j"
        self.endpoint = f"https://{host}/db/{self.database}/query/v2"
        self._auth = (username, password)

    def _run_cypher(self, statement: str, parameters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        import requests

        payload: dict[str, Any] = {"statement": statement}
        if parameters:
            payload["parameters"] = parameters

        resp = requests.post(self.endpoint, auth=self._auth, json=payload, timeout=25)
        if not resp.ok:
            raise RuntimeError(f"Neo4j Query API v2 HTTP {resp.status_code}: {resp.text[:300]}")
        body = resp.json()
        if body.get("errors"):
            raise RuntimeError(f"Neo4j Query API v2 error: {body['errors']}")

        data = body.get("data") or {}
        fields = data.get("fields") or []
        values = data.get("values") or []
        return [dict(zip(fields, row)) for row in values]

    def ping(self) -> bool:
        rows = self._run_cypher("RETURN 1 AS ok")
        return bool(rows and rows[0].get("ok") == 1)

    def close(self) -> None:
        return None

    def clear_all(self) -> None:
        """Delete all nodes and relationships in batches (used on --reset)."""
        while True:
            rows = self._run_cypher(
                "MATCH (n) WITH n LIMIT 1000 DETACH DELETE n RETURN count(n) AS deleted"
            )
            if not rows or rows[0].get("deleted", 0) == 0:
                break

    def import_triples(self, triples_path: Path, batch_size: int = 200, reset: bool = False) -> int:
        if not triples_path.exists():
            raise FileNotFoundError(f"Triples file not found: {triples_path}")
        with triples_path.open("r", encoding="utf-8") as f:
            triples = json.load(f)

        seen: set[tuple[str, str]] = set()
        cleaned: list[dict[str, str]] = []
        for item in triples:
            h = str(item.get("h", "")).strip()
            t = str(item.get("t", "")).strip()
            if not h or not t or (h, t) in seen:
                continue
            seen.add((h, t))
            cleaned.append({"h": h, "t": t})

        if reset:
            self.clear_all()

        cypher = (
            "UNWIND $batch AS row "
            "MERGE (d:设备 {name: row.h}) "
            "MERGE (f:现象 {name: row.t}) "
            "MERGE (d)-[:部件故障]->(f)"
        )
        for i in range(0, len(cleaned), batch_size):
            self._run_cypher(cypher, {"batch": cleaned[i : i + batch_size]})
        return len(cleaned)

    def query_device_faults(self, device: str, fuzzy: bool = True) -> list[dict[str, str]]:
        target = device.strip()
        if not target:
            return []
        exact_cypher = (
            "MATCH (d:设备 {name: $device})-[r]->(f:现象) "
            "RETURN d.name AS device, type(r) AS relation, f.name AS fault LIMIT 50"
        )
        exact_rows = self._run_cypher(exact_cypher, {"device": target})
        if exact_rows or not fuzzy:
            return exact_rows

        fuzzy_cypher = (
            "MATCH (d:设备)-[r]->(f:现象) "
            "WHERE d.name CONTAINS $device OR ($device CONTAINS d.name AND size(d.name) >= 2) "
            "RETURN d.name AS device, type(r) AS relation, f.name AS fault "
            "ORDER BY size(d.name) ASC LIMIT 50"
        )
        return self._run_cypher(fuzzy_cypher, {"device": target})

    def query_fault_devices(self, fault: str, fuzzy: bool = True) -> list[dict[str, str]]:
        target = fault.strip()
        if not target:
            return []
        exact_cypher = (
            "MATCH (d:设备)-[r]->(f:现象 {name: $fault}) "
            "RETURN d.name AS device, type(r) AS relation, f.name AS fault LIMIT 50"
        )
        exact_rows = self._run_cypher(exact_cypher, {"fault": target})
        if exact_rows or not fuzzy:
            return exact_rows

        fuzzy_cypher = (
            "MATCH (d:设备)-[r]->(f:现象) "
            "WHERE f.name CONTAINS $fault OR ($fault CONTAINS f.name AND size(f.name) >= 2) "
            "RETURN d.name AS device, type(r) AS relation, f.name AS fault "
            "ORDER BY size(f.name) ASC LIMIT 50"
        )
        return self._run_cypher(fuzzy_cypher, {"fault": target})

    def verify_fault_relation(self, device: str, fault: str) -> dict[str, Any]:
        cypher = (
            "MATCH (d:设备 {name: $device})-[r]->(f:现象 {name: $fault}) "
            "RETURN type(r) AS relation LIMIT 1"
        )
        rows = self._run_cypher(cypher, {"device": device.strip(), "fault": fault.strip()})
        return {
            "device": device.strip(),
            "fault": fault.strip(),
            "exists": bool(rows),
            "relation": rows[0]["relation"] if rows else None,
        }

    def get_subgraph(self, entities: list[str], limit: int = 40) -> list[dict[str, str]]:
        targets = [e.strip() for e in entities if e and e.strip()]
        if not targets:
            return []
        cypher = (
            "MATCH (d:设备)-[r]->(f:现象) "
            "WHERE any(e IN $entities WHERE d.name CONTAINS e OR f.name CONTAINS e) "
            "RETURN d.name AS device, type(r) AS relation, f.name AS fault LIMIT $limit"
        )
        return self._run_cypher(cypher, {"entities": targets, "limit": limit})

    def stats(self) -> dict[str, int]:
        node_rows = self._run_cypher("MATCH (n) RETURN count(n) AS cnt")
        edge_rows = self._run_cypher("MATCH ()-[r]->() RETURN count(r) AS cnt")
        return {
            "nodes": int(node_rows[0]["cnt"]) if node_rows else 0,
            "edges": int(edge_rows[0]["cnt"]) if edge_rows else 0,
        }


def get_graph_store(settings: Settings | None = None) -> BaseGraphStore:
    """Factory returning the configured GraphStore backend."""
    cfg = settings or get_settings()
    if cfg.graph_backend == "neo4j":
        return Neo4jGraphStore(
            uri=cfg.neo4j_uri,
            username=cfg.neo4j_username,
            password=cfg.neo4j_password,
            database=cfg.neo4j_database,
        )
    return NetworkXGraphStore(cfg.triples_path)
