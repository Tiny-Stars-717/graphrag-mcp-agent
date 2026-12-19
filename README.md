# GraphRAG + MCP Agent | 双路检索与自动化评测

面对“车子有异响”这类描述，先查部件与故障的关系。图谱未命中时，从相似案例提取标准部件名再回查。对带有错误假设的问题，先验证关系，再决定回答或拒答。

[智能体编排](src/agent/graph_agent.py) · [判分规则](src/eval/evaluator.py) · [测试](tests/) · [快速开始](#快速开始)

| 评测范围 | 直接回答 | 向量 RAG | GraphRAG + MCP |
|---|---:|---:|---:|
| 公开示例（20 题） | 10/20 | 15/20 | **17/20** |
| 私有评测（40 题） | 10/40 | 22/40 | **37/40** |

以上为历史规则通过率。两组题不同，不能合并。公开样例中智能体多通过 2 题，平均耗时也从 3.701 s 增至 4.580 s。图谱包含文本中缺失的关系，因此差异也受到信息覆盖范围影响。

## 架构概览

```mermaid
flowchart LR
    Q[用户问题] --> A[LangGraph Agent]
    A --> T[MCP 工具]
    T --> G[Neo4j / NetworkX]
    T --> V[ChromaDB 案例检索]
    V -->|标准实体回查| G
    G --> C[关系核验]
    C --> R[回答或拒答]
    R -.-> E[离线评测]
```

## 怎样解读通过率

部分多实体题只需命中一个预期实体。错误前提题检查否定词和实体命中，仍可能误判。新版逐题记录保留 `passed`，另附 `all_entities_passed`，要求原判分通过且命中全部预期实体。拒答题沿用原规则。这项补充检查衡量覆盖度，无法代替人工核实事实。历史表格没有按新口径重算。

离线检查可执行 `python -m pytest tests/test_scoring.py -q`。完整评测需要可用的模型服务。请仅向获授权的服务发送数据。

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

> 在更贴近真实工业现场的 **40 题 5 大类基准**上：`vector_rag` 在半真半假前提题上准确率为 **0.0%**（无法核验具体事实关系）；而 `graphrag_mcp` 通过 **`verify_fault_relation` 事实验证 + 双路检索** 将半真半假核验提升至 **80.0%**，综合准确率达到 **92.5%**（相对 `pure_llm` 提升 **+67.5 个百分点**、相对 `vector_rag` 提升 **+37.5 个百分点**），工具调用成功率与库外拒答率均为 **100.0%**。（受数据合规限制，原始私有文本与明细未公开。）

### 2. 公开示例数据集（`sample_eval.json`，24 条三元组 / 9 条案例 / 20 题 5 大类评测，模型：`Qwen/Qwen3-8B`）

| 基线方案 | 综合准确率 | 可答准确率 | 库外拒答准确率（防幻觉） | 工具调用成功率 | 平均耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pure_llm`（纯大模型直答） | 50.0% (`10/20`) | 58.8% | **0.0%** | — | 12.845s |
| `vector_rag`（纯向量 RAG） | 75.0% (`15/20`) | 70.6% | **100.0%** | — | 3.701s |
| `graphrag_mcp`（GraphRAG + MCP Agent） | **85.0% (`17/20`)** | **82.4%** | **100.0%** | **100.0%** | 4.580s |

> 注：公开示例集模拟真实工业场景（结构化 FMEA 知识图谱包含比文本故障日志更完整的部件关系，并含口语化多跳综合题）。在该基准下，`graphrag_mcp` 综合准确率达到 **85.0% (`17/20`)**，高于 `vector_rag`（75.0%）与 `pure_llm`（50.0%），库外防幻觉拒答率与工具调用成功率均达 **100.0%**，可通过下方步骤运行。可在本地切换 `DATA_MODE=private` 跑更大规模私有工业数据评测。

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
