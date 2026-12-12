# 工业/汽车故障诊断 GraphRAG + MCP Agent 与自动化评测系统

> 基于工业/汽车故障实体关系知识图谱与原始故障语料，构建 **Neo4j AuraDB / NetworkX 图谱 + ChromaDB 向量双路检索**、**MCP Server 标准工具服务端**、**LangGraph GraphRAG Agent 编排** 与 **Pytest / Eval Harness 三基线自动化评测体系**。

## 架构概览

```text
自然语言提问 ──▶ LangGraph GraphRAG Agent (OpenAI-compatible Tool Calling)
                     ├── MCP Tool: search_fault_cases    ──▶ ChromaDB (BAAI/bge-small-zh-v1.5)
                     ├── MCP Tool: query_device_faults   ──▶ Neo4j AuraDB / NetworkX
                     ├── MCP Tool: query_fault_devices   ──▶ Neo4j AuraDB / NetworkX
                     └── MCP Tool: verify_fault_relation ──▶ 事实验证与库外拒答防幻觉
```

## 界面与评测预览

| 智能诊断与交互式知识子图 | 自动化三基线评测看板 |
| :---: | :---: |
| ![智能诊断与知识子图](docs/diagnosis_subgraph.png) | ![自动化评测看板](docs/eval_dashboard.png) |

## 实测三基线对比

### 1. 私有工业故障数据集（4,716 节点 / 5,129 条唯一三元组 / 1,491 条案例，40 题 5 大类分层评测，模型：`Qwen/Qwen3-8B`）

| 基线方案 | 综合准确率 | 可答准确率 | 单跳正向 (`12题`) | 反向排查 (`10题`) | 模糊口语 (`5题`) | 半真半假核验 (`5题`) | 库外拒答 (`8题`) | 工具调用成功率 | 平均耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pure_llm`（纯大模型直答） | 25.0% | 31.3% | 41.7% | 10.0% | 60.0% | 20.0% | **0.0%** | — | 15.607s |
| `vector_rag`（纯向量 RAG） | 55.0% | 43.8% | 66.7% | 20.0% | **80.0%** | **0.0%** | **100.0%** | — | 4.828s |
| `graphrag_mcp`（GraphRAG + MCP Agent） | **92.5%** | **90.6%** | **100.0%** | **100.0%** | 60.0% | **80.0%** | **100.0%** | **100.0%** | 5.723s |

> 在更贴近真实工业现场的 **40 题 5 大类基准**上：`vector_rag` 在半真半假前提题上准确率为 **0.0%**（无法核验具体事实关系）；而 `graphrag_mcp` 通过 **`verify_fault_relation` 事实验证 + 双路检索** 将半真半假核验提升至 **80.0%**，综合准确率达到 **92.5%**（相对 `pure_llm` 提升 **+67.5 个百分点**、相对 `vector_rag` 提升 **+37.5 个百分点**），工具调用成功率与库外拒答率均保持 **100.0%**。（受数据合规限制，原始私有文本与明细未公开。）

### 2. 公开示例数据集（`sample_eval.json`，24 条三元组 / 9 条案例 / 18 题 5 大类评测，模型：`Qwen/Qwen3-8B`）

| 基线方案 | 综合准确率 | 可答准确率 | 单跳正向 (`4题`) | 反向排查 (`4题`) | 模糊多跳 (`3题`) | 半真半假核验 (`4题`) | 库外拒答 (`3题`) | 工具调用成功率 | 平均耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pure_llm`（纯大模型直答） | 50.0% | 60.0% | 75.0% | 50.0% | 100.0% | 25.0% | **0.0%** | — | 14.212s |
| `vector_rag`（纯向量 RAG） | 77.8% | 73.3% | 75.0% | 75.0% | 66.7% | 75.0% | **100.0%** | — | 3.703s |
| `graphrag_mcp`（GraphRAG + MCP Agent） | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | 4.436s |

> 注：公开示例集模拟真实工业场景（结构化 FMEA 知识图谱包含比文本故障日志更完整的部件关系）。在该基准下，`graphrag_mcp` 综合准确率达到 **100.0%（18/18）**，显著优于 `vector_rag`（77.8%）与 `pure_llm`（50.0%），库外防幻觉拒答率与工具调用成功率均达 **100.0%**，且支持零配置一键复现。可在本地切换 `DATA_MODE=private` 跑更大规模私有工业数据评测。

## 快速开始

1. **配置环境并准备 `.env`**：
   ```bash
   pip install -r requirements.txt
   cp .env.example .env   # Windows CMD/PowerShell 可用 copy .env.example .env
   ```
   在 `.env` 中填入 `LLM_API_KEY`（支持硅基流动 / 阿里云百炼 / DeepSeek / Ollama）与可选的 `NEO4J_*` 云端凭据。

2. **导入知识图谱与构建向量索引**：
   ```powershell
   python -m src.knowledge.ingest --reset
   ```

3. **运行三基线自动化评测**：
   ```powershell
   python -m src.eval.evaluator
   ```

4. **运行单元测试与集成测试**：
   ```powershell
   pytest -v
   ```

5. **启动 Streamlit 可视化交互界面**：
   ```powershell
   streamlit run app.py
   ```

## 切换本地私有工业数据集（仅本地使用）

1. 将私有 `triples.json` 与 `train.json` 放入 `data/private/`（已被 `.gitignore` 屏蔽）。
2. 生成私有评测集（可选）：
   ```powershell
   python -c "from pathlib import Path; from src.eval.evaluator import generate_private_eval_set; print(generate_private_eval_set(Path('data/private/train.json'), Path('data/private/eval_set.json'), n=40))"
   ```
3. 将 `.env` 中的 `DATA_MODE=sample` 改为 `DATA_MODE=private`，然后重新执行 `python -m src.knowledge.ingest --reset` 与 `python -m src.eval.evaluator`。

## 数据合规说明

- 受数据协议限制，原始工业故障数据集（`data/private/`）及凭据文件（`.env`、`Neo4j-*.txt`）均已通过 `.gitignore` 严格隔离，未上传至仓库。
- 仓库在 `data/sample/` 中提供了同格式的脱敏汽车故障示例数据与评测样例，可直接复现完整流程。
