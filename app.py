"""Streamlit interactive UI for the Industrial Fault Diagnosis GraphRAG + MCP Agent."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

from src.agent.graph_agent import FaultDiagnosisAgent
from src.config import PROJECT_ROOT, get_settings
from src.mcp_server.server import get_stores

st.set_page_config(page_title="工业故障诊断 GraphRAG + MCP Agent", layout="wide")

settings = get_settings()

st.title("工业/汽车故障诊断 GraphRAG + MCP Agent")

SAMPLE_QUESTIONS = (
    [
        "发动机熄火可能涉及哪些故障现象和案例？",
        "车子行驶中熄火或异响怎么排查？",
        "出现积碳或怠速不稳，可能是哪些部件出了问题？",
        "车载HUD抬头显示投影偏色在图谱里对应什么部件？",
    ]
    if settings.data_mode == "private"
    else [
        "发动机常见有哪些故障现象？",
        "出现积碳或启动困难，可能是哪些部件出了问题？",
        "车子最近油耗变高而且怠速不稳，主要排查哪两个部件？",
        "车载HUD抬头显示投影偏色在图谱里对应什么部件？",
    ]
)


def _render_subgraph(triples: list[dict[str, str]], height: str = "420px") -> str:
    net = Network(
        height=height,
        width="100%",
        directed=True,
        bgcolor="#ffffff",
        cdn_resources="remote",
    )
    added: set[str] = set()
    for t in triples:
        dev = t.get("device", "")
        flt = t.get("fault", "")
        rel = t.get("relation", "部件故障")
        if not dev or not flt:
            continue
        if dev not in added:
            net.add_node(dev, label=dev, color="#3b82f6", font={"color": "#ffffff"}, shape="box")
            added.add(dev)
        if flt not in added:
            net.add_node(flt, label=flt, color="#f97316", font={"color": "#ffffff"}, shape="ellipse")
            added.add(flt)
        net.add_edge(dev, flt, label=rel)

    net.set_options(
        json.dumps(
            {
                "interaction": {
                    "navigationButtons": True,
                    "keyboard": True,
                    "zoomView": True,
                    "dragView": True,
                    "hover": True,
                },
                "physics": {
                    "barnesHut": {
                        "gravitationalConstant": -3000,
                        "springLength": 130,
                    }
                },
            }
        )
    )
    html_str = net.generate_html()
    html_str = html_str.replace('<script src="lib/bindings/utils.js"></script>', "")

    toolbar = """
    <div style="position:fixed;top:10px;right:12px;z-index:9999;display:flex;gap:6px;background:rgba(255,255,255,0.92);padding:5px 8px;border:1px solid #e2e8f0;border-radius:8px;box-shadow:0 2px 6px rgba(0,0,0,0.08);font-family:sans-serif;">
      <button onclick="if(window.network){network.moveTo({scale:network.getScale()*1.25});}" style="cursor:pointer;padding:3px 8px;border:1px solid #cbd5e1;border-radius:4px;background:#fff;">放大 +</button>
      <button onclick="if(window.network){network.moveTo({scale:network.getScale()*0.8});}" style="cursor:pointer;padding:3px 8px;border:1px solid #cbd5e1;border-radius:4px;background:#fff;">缩小 -</button>
      <button onclick="if(window.network){network.fit({animation:true});}" style="cursor:pointer;padding:3px 8px;border:1px solid #cbd5e1;border-radius:4px;background:#fff;">复位</button>
      <button onclick="var c=document.querySelector('canvas');if(c){var a=document.createElement('a');a.href=c.toDataURL('image/png');a.download='fault_subgraph.png';a.click();}" style="cursor:pointer;padding:3px 8px;border:1px solid #3b82f6;border-radius:4px;background:#3b82f6;color:#fff;">导出 PNG</button>
    </div>
    """
    return html_str.replace("</body>", f"{toolbar}</body>")


@st.dialog("知识图谱子图（放大视图）", width="large")
def _show_enlarged_subgraph(triples: list[dict[str, str]]) -> None:
    large_html = _render_subgraph(triples, height="620px")
    st.download_button(
        "💾 保存完整交互图谱 (HTML)",
        data=large_html.encode("utf-8"),
        file_name="fault_subgraph.html",
        mime="text/html",
    )
    components.html(large_html, height=640, scrolling=False)


@st.cache_resource
def _load_agent_and_stats():
    graph_store, vector_store = get_stores()
    agent = FaultDiagnosisAgent(settings)
    return agent, graph_store.stats(), vector_store.count()


try:
    agent, g_stats, v_count = _load_agent_and_stats()
    init_err = None
except Exception as exc:
    agent, g_stats, v_count = None, {"nodes": 0, "edges": 0}, 0
    init_err = str(exc)

st.session_state.setdefault("question_input", "")
st.session_state.setdefault("auto_run", False)


def _select_sample(q: str) -> None:
    st.session_state["question_input"] = q
    st.session_state["auto_run"] = True


with st.sidebar:
    st.header("运行配置与底座状态")
    st.text(f"数据模式: {settings.data_mode}")
    st.text(f"图谱后端: {settings.graph_backend}")
    st.text(f"推理模型: {settings.llm_model}")
    st.metric("图谱节点 / 边数", f"{g_stats['nodes']} / {g_stats['edges']}")
    st.metric("向量库案例数", v_count)

    st.divider()
    st.subheader("示例问题（点击直接诊断）")
    for idx, sq in enumerate(SAMPLE_QUESTIONS):
        st.button(
            sq,
            key=f"sample_q_{idx}",
            width="stretch",
            on_click=_select_sample,
            args=(sq,),
        )

if init_err:
    st.error(f"系统初始化失败：{init_err}")

tab_chat, tab_eval = st.tabs(["智能诊断对话", "自动化评测看板"])

with tab_chat:
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "last_response" not in st.session_state:
        st.session_state["last_response"] = None

    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        st.subheader("故障自然语言提问")
        question = st.text_input("输入设备故障或现象描述：", key="question_input")
        run_clicked = st.button("开始诊断", type="primary")
        should_run = run_clicked or st.session_state.pop("auto_run", False)
        if should_run and question.strip() and agent is not None:
            try:
                with st.spinner("Agent 正在规划并调用 MCP 工具..."):
                    resp = agent.run(question.strip())
                st.session_state["last_response"] = resp
                st.session_state["chat_history"].append({"q": question.strip(), "resp": resp})
            except Exception as exc:
                st.error(f"诊断调用失败：{exc}")

        for item in reversed(st.session_state["chat_history"]):
            st.markdown(f"**问题：** {item['q']}")
            r = item["resp"]
            if r.refused:
                st.warning(r.answer)
            else:
                st.success(r.answer)
            st.caption(f"耗时: {r.latency_sec}s | 调用 MCP 工具: {len(r.tool_calls)} 次")
            st.divider()

    with col_right:
        st.subheader("知识图谱子图 & MCP 工具调用轨迹")
        last_resp = st.session_state.get("last_response")
        if last_resp is None:
            st.caption("发起一次诊断提问后，这里将实时展示知识图谱子图与 MCP 工具调用轨迹。")
        else:
            if last_resp.retrieved_triples:
                st.markdown("**检索命中的知识子图（蓝色=设备，橙色=故障现象）**")
                html_str = _render_subgraph(last_resp.retrieved_triples, height="420px")
                btn_col1, btn_col2 = st.columns(2)
                with btn_col1:
                    if st.button("🔍 放大全屏查看", width="stretch"):
                        _show_enlarged_subgraph(last_resp.retrieved_triples)
                with btn_col2:
                    st.download_button(
                        "💾 保存图谱 (HTML)",
                        data=html_str.encode("utf-8"),
                        file_name="fault_subgraph.html",
                        mime="text/html",
                        width="stretch",
                    )
                components.html(html_str, height=440, scrolling=False)
            else:
                st.info("本次查询未命中图谱三元组关系。")

            st.divider()
            st.markdown("**MCP 工具调用轨迹（Trace）**")
            for i, tc in enumerate(last_resp.tool_calls, start=1):
                with st.expander(f"Step {i}: `{tc['tool']}`", expanded=(i == 1)):
                    st.json({"arguments": tc["arguments"], "result": tc["result"]})

with tab_eval:
    st.subheader("基线消融对比（Pure LLM vs Vector RAG vs GraphRAG+MCP）")
    eval_dir = PROJECT_ROOT / "eval_outputs"
    summary_files = sorted(eval_dir.glob("summary_*.json")) if eval_dir.exists() else []

    if not summary_files:
        st.info("暂无评测结果。请在终端运行 `python -m src.eval.evaluator` 生成三基线对比数据。")
    else:
        selected_file = st.selectbox(
            "选择评测结果文件",
            summary_files,
            format_func=lambda p: p.name,
        )
        summary_data = json.loads(Path(selected_file).read_text(encoding="utf-8"))
        df = pd.DataFrame(summary_data)
        st.dataframe(df, width="stretch")

        chart_df = df.set_index("baseline")[["overall_accuracy", "answer_accuracy", "refusal_accuracy", "tool_call_success_rate"]]
        st.bar_chart(chart_df)

        mode_suffix = selected_file.stem.replace("summary_", "")
        bad_file = eval_dir / f"bad_cases_{mode_suffix}.json"
        if bad_file.exists():
            bad_cases = json.loads(bad_file.read_text(encoding="utf-8"))
            st.markdown(f"**Bad Case 明细（共 {len(bad_cases)} 条）**")
            for bc in bad_cases:
                with st.expander(f"[{bc.get('baseline')}] {bc.get('id')} - {bc.get('question')}"):
                    st.write("预期实体:", bc.get("expected_entities"), "| 应拒答:", bc.get("should_refuse"))
                    st.write("模型回答:", bc.get("answer"))
