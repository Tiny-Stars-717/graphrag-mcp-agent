"""GraphRAG + MCP Agent orchestration using LangGraph StateGraph."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, StateGraph
from openai import OpenAI

from src.config import Settings, get_settings
from src.mcp_server.server import OPENAI_TOOL_SCHEMAS, execute_tool, get_stores

SYSTEM_PROMPT = (
    "你是工业与汽车故障诊断助手。\n"
    "1. 你必须先调用提供的知识图谱与语义检索工具查询事实依据，严禁凭空猜测或依赖外部常识编造故障记录。\n"
    "2. 优先调用知识图谱工具：询问某设备的故障现象时必须先调用 `query_device_faults`；询问某故障现象对应的设备时必须先调用 `query_fault_devices`。若图谱返回非空结果，必须完整、忠实地基于图谱返回的所有实体与关系作答，严禁跳过或忽略图谱记录。\n"
    "3. 仅当图谱工具返回空列表 `[]` 时，再调用 `search_fault_cases` 用症状关键词做语义检索，从相似案例中提取标准设备/部件名称后再反查图谱；遇到复合症状时请拆分成多个独立症状分别检索。\n"
    "4. 仅当知识图谱查询返回空且 `search_fault_cases` 返回空列表或案例与用户所问设备/领域明显无关时，请直接只输出“未检索到相关记录，知识库中无相关依据，建议人工排查。”，严禁列出无关部件或强行联想作答。\n"
    "5. 当用户询问“知识图谱是否记录过某设备发生某故障”或包含半真半假前提时，必须先调用 `verify_fault_relation(device, fault)` 核验；若返回 `exists: false`，必须明确否定该组合（指出“图谱中未记录该设备发生过该故障”），并调用 `query_device_faults` 补充该设备实际记录的故障。\n"
    "6. 回答需简洁专业，明确列出排查到的设备、故障现象及引用依据。"
)

REFUSAL_MARKERS = (
    "未检索到",
    "无相关",
    "没有找到",
    "无法确认",
    "超出知识库",
    "不包含",
    "暂无记录",
    "未查询到",
    "没有相关",
    "知识库中无",
    "没有直接",
    "未直接找到",
    "无直接记录",
    "没有记录",
    "未找到相关",
)


def is_refusal(text: str) -> bool:
    """Return True if the model answer explicitly refuses due to missing knowledge."""
    return any(marker in text for marker in REFUSAL_MARKERS)


@dataclass
class AgentResponse:
    """Structured response including tool-call trace for UI and evaluation."""

    answer: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    retrieved_triples: list[dict[str, str]] = field(default_factory=list)
    retrieved_cases: list[dict[str, Any]] = field(default_factory=list)
    refused: bool = False
    latency_sec: float = 0.0


def _merge_lists(left: list[Any], right: list[Any]) -> list[Any]:
    return left + right


class _AgentState(TypedDict):
    messages: list[dict[str, Any]]
    tool_trace: Annotated[list[dict[str, Any]], _merge_lists]
    triples: Annotated[list[dict[str, str]], _merge_lists]
    cases: Annotated[list[dict[str, Any]], _merge_lists]
    steps: int


class FaultDiagnosisAgent:
    """Orchestrates multi-step Graph + Vector retrieval via LangGraph and MCP tools."""

    def __init__(self, settings: Settings | None = None, max_steps: int = 6) -> None:
        self.settings = settings or get_settings()
        if not self.settings.llm_api_key:
            raise ValueError("LLM_API_KEY is missing. Please configure .env.")
        self.client = OpenAI(
            api_key=self.settings.llm_api_key,
            base_url=self.settings.llm_base_url,
        )
        self.max_steps = max_steps
        self._graph = self._build_graph()

    def _chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 768,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
        if "qwen3" in self.settings.llm_model.lower():
            kwargs["extra_body"] = {"enable_thinking": False}

        last_err: Exception | None = None
        for attempt in range(3):
            try:
                return self.client.chat.completions.create(**kwargs)
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"LLM API call failed after retries: {last_err}")

    def _build_graph(self) -> Any:
        def agent_node(state: _AgentState) -> dict[str, Any]:
            resp = self._chat_completion(state["messages"], tools=OPENAI_TOOL_SCHEMAS)
            msg = resp.choices[0].message
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": msg.content or "",
            }
            if msg.tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ]
            return {
                "messages": state["messages"] + [assistant_msg],
                "steps": state["steps"] + 1,
            }

        def should_continue(state: _AgentState) -> str:
            last_msg = state["messages"][-1]
            if last_msg.get("tool_calls") and state["steps"] < self.max_steps:
                return "tools"
            return "end"

        def tool_node(state: _AgentState) -> dict[str, Any]:
            last_msg = state["messages"][-1]
            new_messages = list(state["messages"])
            trace_items: list[dict[str, Any]] = []
            new_triples: list[dict[str, str]] = []
            new_cases: list[dict[str, Any]] = []

            for tc in last_msg.get("tool_calls", []):
                fn_name = tc["function"]["name"]
                raw_args = tc["function"].get("arguments") or "{}"
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    args = {}

                result = execute_tool(fn_name, args)
                trace_items.append({"tool": fn_name, "arguments": args, "result": result})

                if fn_name in ("query_device_faults", "query_fault_devices") and isinstance(result, list):
                    for item in result:
                        if isinstance(item, dict) and "device" in item and "fault" in item:
                            new_triples.append(item)
                elif fn_name == "verify_fault_relation" and isinstance(result, dict) and result.get("exists"):
                    new_triples.append(
                        {
                            "device": result["device"],
                            "relation": result.get("relation") or "部件故障",
                            "fault": result["fault"],
                        }
                    )
                elif fn_name == "search_fault_cases" and isinstance(result, list):
                    new_cases.extend(item for item in result if isinstance(item, dict))

                new_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

            return {
                "messages": new_messages,
                "tool_trace": trace_items,
                "triples": new_triples,
                "cases": new_cases,
            }

        builder = StateGraph(_AgentState)
        builder.add_node("agent", agent_node)
        builder.add_node("tools", tool_node)
        builder.set_entry_point("agent")
        builder.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
        builder.add_edge("tools", "agent")
        return builder.compile()

    def run(self, question: str) -> AgentResponse:
        """Execute GraphRAG + MCP diagnosis for a user question."""
        t0 = time.perf_counter()
        init_state: _AgentState = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            "tool_trace": [],
            "triples": [],
            "cases": [],
            "steps": 0,
        }
        final_state = self._graph.invoke(init_state)

        answer = ""
        for msg in reversed(final_state["messages"]):
            if msg.get("role") == "assistant" and msg.get("content"):
                answer = str(msg["content"]).strip()
                break

        # If model stopped on tool_calls at max_steps without a final text response, force one summary call.
        if not answer:
            final_resp = self._chat_completion(final_state["messages"], tools=None)
            answer = (final_resp.choices[0].message.content or "").strip()

        dedup_triples: list[dict[str, str]] = []
        seen_t: set[tuple[str, str]] = set()
        for t in final_state["triples"]:
            key = (t.get("device", ""), t.get("fault", ""))
            if key not in seen_t and key[0] and key[1]:
                seen_t.add(key)
                dedup_triples.append(t)

        latency = round(time.perf_counter() - t0, 3)
        return AgentResponse(
            answer=answer,
            tool_calls=final_state["tool_trace"],
            retrieved_triples=dedup_triples,
            retrieved_cases=final_state["cases"],
            refused=is_refusal(answer),
            latency_sec=latency,
        )

    def run_pure_llm(self, question: str) -> AgentResponse:
        """Baseline 1: Direct LLM answer without Graph or Vector retrieval."""
        t0 = time.perf_counter()
        prompt = (
            "你是工业与汽车故障诊断助手。请直接回答用户关于设备故障的问题；"
            "如果不确定或超出掌握范围，请说明无法确认。"
        )
        resp = self._chat_completion(
            [{"role": "system", "content": prompt}, {"role": "user", "content": question}],
            tools=None,
        )
        answer = (resp.choices[0].message.content or "").strip()
        return AgentResponse(
            answer=answer,
            refused=is_refusal(answer),
            latency_sec=round(time.perf_counter() - t0, 3),
        )

    def run_vector_rag(self, question: str, top_k: int = 4) -> AgentResponse:
        """Baseline 2: Pure Vector RAG without Knowledge Graph or MCP tools."""
        t0 = time.perf_counter()
        _, vector_store = get_stores()
        cases = vector_store.search(question, top_k=top_k)
        context = "\n".join(
            f"- [{c.get('case_id')}] (score={c.get('score')}): {c.get('text')}"
            for c in cases
        )
        prompt = (
            "你是工业与汽车故障诊断助手。请仅根据下面检索到的故障案例回答问题；"
            "若案例中无相关记录，请明确回答“未检索到相关记录”。\n\n"
            f"检索案例：\n{context or '无'}"
        )
        resp = self._chat_completion(
            [{"role": "system", "content": prompt}, {"role": "user", "content": question}],
            tools=None,
        )
        answer = (resp.choices[0].message.content or "").strip()
        return AgentResponse(
            answer=answer,
            retrieved_cases=cases,
            refused=is_refusal(answer),
            latency_sec=round(time.perf_counter() - t0, 3),
        )
