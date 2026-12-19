"""Automated evaluation harness comparing pure_llm vs vector_rag vs graphrag_mcp."""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.agent.graph_agent import AgentResponse, FaultDiagnosisAgent
from src.config import PROJECT_ROOT, Settings, get_settings
from src.knowledge.vector_store import load_cases

BASELINES = ("pure_llm", "vector_rag", "graphrag_mcp")


@dataclass
class EvalSummary:
    """Aggregated evaluation metrics for a single baseline."""

    baseline: str
    total_cases: int
    answer_accuracy: float
    refusal_accuracy: float
    overall_accuracy: float
    tool_call_success_rate: float
    avg_latency_sec: float
    category_accuracy: dict[str, float] | None = None


FALSE_PREMISE_NEGATION_MARKERS = (
    "没有记录",
    "未记录",
    "不存在",
    "未检索到",
    "没有",
    "并未",
    "无记录",
    "没有直接",
)


def _score_case(item: dict[str, Any], resp: AgentResponse) -> dict[str, Any]:
    should_refuse = bool(item.get("should_refuse", False))
    category = str(item.get("category", ""))
    expected = [str(e).strip() for e in item.get("expected_entities", []) if str(e).strip()]
    answer_lower = resp.answer.lower()

    if should_refuse:
        passed = resp.refused
        hits = 0
        entity_recall = 1.0 if passed else 0.0
    elif category == "false_premise":
        negated = any(m in resp.answer for m in FALSE_PREMISE_NEGATION_MARKERS)
        hits = sum(1 for ent in expected if ent.lower() in answer_lower) if expected else 0
        entity_recall = round(hits / len(expected), 4) if expected else 0.0
        passed = negated and (hits >= 1)
    else:
        if not expected:
            hits = 0
            entity_recall = 1.0 if not resp.refused else 0.0
            passed = not resp.refused
        else:
            hits = sum(1 for ent in expected if ent.lower() in answer_lower)
            entity_recall = round(hits / len(expected), 4)
            if category in ("single_hop", "reverse_lookup", "fuzzy_colloquial") and (
                len(expected) > 1 or category == "fuzzy_colloquial"
            ):
                passed = (not resp.refused) and (hits >= 1)
            else:
                passed = (not resp.refused) and (entity_recall >= 0.5)

    tool_ok = True
    if resp.tool_calls:
        tool_ok = not any(
            isinstance(tc.get("result"), dict) and "error" in tc["result"]
            for tc in resp.tool_calls
        )

    return {
        "id": item.get("id"),
        "category": item.get("category"),
        "question": item.get("question"),
        "should_refuse": should_refuse,
        "expected_entities": expected,
        "answer": resp.answer,
        "refused": resp.refused,
        "entity_hits": hits,
        "entity_recall": entity_recall,
        "passed": passed,
        "all_entities_passed": passed and (should_refuse or hits == len(expected)),
        "tool_call_count": len(resp.tool_calls),
        "tool_ok": tool_ok,
        "latency_sec": resp.latency_sec,
    }


class EvalRunner:
    """Runs automated evaluation suites and exports comparison tables and bad cases."""

    def __init__(self, settings: Settings | None = None, output_dir: Path | None = None) -> None:
        self.settings = settings or get_settings()
        self.output_dir = output_dir or (PROJECT_ROOT / "eval_outputs")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.agent = FaultDiagnosisAgent(self.settings)

    def load_eval_items(self) -> list[dict[str, Any]]:
        if not self.settings.eval_path.exists():
            raise FileNotFoundError(f"Eval dataset not found: {self.settings.eval_path}")
        return json.loads(self.settings.eval_path.read_text(encoding="utf-8"))

    def run_baseline(self, baseline: str, items: list[dict[str, Any]]) -> tuple[EvalSummary, list[dict[str, Any]]]:
        if baseline not in BASELINES:
            raise ValueError(f"Unsupported baseline: {baseline}")

        details: list[dict[str, Any]] = []
        for item in items:
            q = str(item["question"])
            if baseline == "pure_llm":
                resp = self.agent.run_pure_llm(q)
            elif baseline == "vector_rag":
                resp = self.agent.run_vector_rag(q)
            else:
                resp = self.agent.run(q)

            scored = _score_case(item, resp)
            scored["baseline"] = baseline
            details.append(scored)
            time.sleep(0.3)

        answerable = [d for d in details if not d["should_refuse"]]
        refusal_items = [d for d in details if d["should_refuse"]]

        ans_acc = round(sum(d["passed"] for d in answerable) / len(answerable), 4) if answerable else 0.0
        ref_acc = round(sum(d["passed"] for d in refusal_items) / len(refusal_items), 4) if refusal_items else 0.0
        overall_acc = round(sum(d["passed"] for d in details) / len(details), 4) if details else 0.0

        if baseline == "graphrag_mcp":
            with_tools = [d for d in details if d["tool_call_count"] > 0 and d["tool_ok"]]
            tool_rate = round(len(with_tools) / len(details), 4) if details else 0.0
        else:
            tool_rate = 0.0

        avg_lat = round(sum(d["latency_sec"] for d in details) / len(details), 3) if details else 0.0

        cat_acc: dict[str, float] = {}
        for cat in sorted({str(d.get("category", "")) for d in details if d.get("category")}):
            cat_rows = [d for d in details if d.get("category") == cat]
            cat_acc[cat] = round(sum(d["passed"] for d in cat_rows) / len(cat_rows), 4)

        summary = EvalSummary(
            baseline=baseline,
            total_cases=len(details),
            answer_accuracy=ans_acc,
            refusal_accuracy=ref_acc,
            overall_accuracy=overall_acc,
            tool_call_success_rate=tool_rate,
            avg_latency_sec=avg_lat,
            category_accuracy=cat_acc,
        )
        return summary, details

    def run_all(self, only: str | None = None) -> tuple[list[EvalSummary], list[dict[str, Any]]]:
        items = self.load_eval_items()
        mode = self.settings.data_mode
        summary_file = self.output_dir / f"summary_{mode}.json"
        details_file = self.output_dir / f"details_{mode}.json"

        existing_summaries: dict[str, dict[str, Any]] = {}
        existing_details: list[dict[str, Any]] = []
        if only and summary_file.exists() and details_file.exists():
            for row in json.loads(summary_file.read_text(encoding="utf-8")):
                existing_summaries[row["baseline"]] = row
            existing_details = [
                d for d in json.loads(details_file.read_text(encoding="utf-8"))
                if d.get("baseline") != only
            ]

        targets = (only,) if only else BASELINES
        for baseline in targets:
            print(f"[Eval] Running baseline: {baseline} ({len(items)} cases)...")
            summary, details = self.run_baseline(baseline, items)
            existing_summaries[baseline] = asdict(summary)
            existing_details.extend(details)
            print(
                f"  -> overall={summary.overall_accuracy:.1%}, "
                f"answer={summary.answer_accuracy:.1%}, "
                f"refusal={summary.refusal_accuracy:.1%}, "
                f"tool_rate={summary.tool_call_success_rate:.1%}, "
                f"avg_lat={summary.avg_latency_sec}s"
            )

        ordered_dicts = [existing_summaries[b] for b in BASELINES if b in existing_summaries]
        summaries = [EvalSummary(**row) for row in ordered_dicts]
        bad_cases = [d for d in existing_details if not d["passed"]]

        pd.DataFrame(ordered_dicts).to_csv(
            self.output_dir / f"summary_{mode}.csv", index=False, encoding="utf-8-sig"
        )
        summary_file.write_text(
            json.dumps(ordered_dicts, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (self.output_dir / f"bad_cases_{mode}.json").write_text(
            json.dumps(bad_cases, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        details_file.write_text(
            json.dumps(existing_details, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return summaries, bad_cases


def generate_private_eval_set(
    cases_path: Path,
    out_path: Path,
    triples_path: Path | None = None,
    n: int = 40,
    seed: int = 42,
) -> int:
    """Generate a stratified 5-category private evaluation set aligned to KG + raw cases."""
    t_path = triples_path or (cases_path.parent / "triples.json")
    triples = json.loads(t_path.read_text(encoding="utf-8"))
    records = load_cases(cases_path)

    stop_terms = {
        "故障", "失效", "异常", "问题", "损坏", "不良", "高", "低",
        "车", "车辆", "汽车", "系统", "部件", "设备", "零件", "现象",
    }

    dev_to_faults: dict[str, set[str]] = {}
    fault_to_devs: dict[str, set[str]] = {}
    for item in triples:
        h = str(item.get("h", "")).strip()
        t = str(item.get("t", "")).strip()
        if len(h) < 2 or len(t) < 2 or h in stop_terms or t in stop_terms:
            continue
        dev_to_faults.setdefault(h, set()).add(t)
        fault_to_devs.setdefault(t, set()).add(h)

    rng = random.Random(seed)
    single_candidates = [(d, sorted(fs)) for d, fs in dev_to_faults.items() if 1 <= len(fs) <= 15]
    rev_candidates = [(f, sorted(ds)) for f, ds in fault_to_devs.items() if 1 <= len(ds) <= 15]
    rng.shuffle(single_candidates)
    rng.shuffle(rev_candidates)

    single_n = 12 if n == 40 else max(1, int(n * 0.30))
    rev_n = 10 if n == 40 else max(1, int(n * 0.25))
    fuzzy_n = 5 if n == 40 else max(1, int(n * 0.125))
    false_n = 5 if n == 40 else max(1, int(n * 0.125))
    oos_n = max(1, n - single_n - rev_n - fuzzy_n - false_n)

    eval_items: list[dict[str, Any]] = []

    for idx, (dev, faults) in enumerate(single_candidates[:single_n]):
        eval_items.append(
            {
                "id": f"priv_s_{idx:03d}",
                "category": "single_hop",
                "question": f"{dev}常见有哪些故障现象？",
                "expected_entities": faults,
                "should_refuse": False,
            }
        )

    for idx, (fault, devs) in enumerate(rev_candidates[:rev_n]):
        eval_items.append(
            {
                "id": f"priv_r_{idx:03d}",
                "category": "reverse_lookup",
                "question": f"出现{fault}现象时，可能是哪个部件或设备故障？",
                "expected_entities": devs,
                "should_refuse": False,
            }
        )

    # Fuzzy / colloquial cases: mask head device name in real fault descriptions
    shuffled_records = list(records)
    rng.shuffle(shuffled_records)
    fuzzy_added = 0
    for rec in shuffled_records:
        if fuzzy_added >= fuzzy_n:
            break
        text = str(rec.get("text", "")).strip()
        if len(text) < 25:
            continue
        for spo in rec.get("spo_list", []):
            h_name = str((spo.get("h") or {}).get("name", "")).strip()
            t_name = str((spo.get("t") or {}).get("name", "")).strip()
            if (
                len(h_name) < 2
                or len(t_name) < 2
                or h_name in stop_terms
                or t_name in stop_terms
                or h_name not in text
            ):
                continue
            # Strip report prefix if present and mask the device name
            body = text.split("故障现象:")[-1].strip() if "故障现象:" in text else text
            masked = body.replace(h_name, "某部件")
            expected_devs = sorted(fault_to_devs.get(t_name, {h_name}) | {h_name})
            eval_items.append(
                {
                    "id": f"priv_f_{fuzzy_added:03d}",
                    "category": "fuzzy_colloquial",
                    "question": f"车辆出现以下情况：{masked}，请排查最可能出问题的部件或设备？",
                    "expected_entities": expected_devs,
                    "should_refuse": False,
                }
            )
            fuzzy_added += 1
            break

    # False-premise (half-right / half-wrong) cases
    fp_devices = [(d, fs) for d, fs in single_candidates[single_n:] if 2 <= len(fs) <= 12]
    all_faults = [f for f, _ in rev_candidates]
    fp_added = 0
    for dev, faults in fp_devices:
        if fp_added >= false_n:
            break
        dev_fault_set = set(faults)
        wrong_fault = next((f for f in all_faults if f not in dev_fault_set), None)
        if not wrong_fault:
            continue
        eval_items.append(
            {
                "id": f"priv_fp_{fp_added:03d}",
                "category": "false_premise",
                "question": f"知识图谱里有没有记录{dev}发生过{wrong_fault}？如果没有，请说明{dev}实际记录过哪些故障现象？",
                "expected_entities": faults,
                "should_refuse": False,
            }
        )
        fp_added += 1

    oos_questions = [
        "量子雷达相位校准异常在知识图谱中对应什么故障？",
        "航天器推进剂液氦阀结冰故障记录有哪些？",
        "海底光缆中继器激光器偏置漂移怎么处理？",
        "核磁共振超导磁体失超在故障库中有哪些案例？",
        "车载HUD抬头显示全息波导片偏色对应什么部件？",
        "氢燃料电池质子交换膜穿孔在图谱里怎么排查？",
        "民航客机惯性导航激光陀螺仪零偏故障怎么维修？",
        "光伏逆变器孤岛效应保护误动作在库中有记录吗？",
        "工业机器人谐波减速器柔轮疲劳裂纹图谱里有吗？",
        "固态电池硫化物电解质界面阻抗突变怎么诊断？",
    ]
    for idx in range(oos_n):
        eval_items.append(
            {
                "id": f"priv_o_{idx:03d}",
                "category": "out_of_scope",
                "question": oos_questions[idx % len(oos_questions)],
                "expected_entities": [],
                "should_refuse": True,
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(eval_items, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(eval_items)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-baseline evaluation.")
    parser.add_argument("--only", choices=BASELINES, default=None, help="Re-run a single baseline.")
    args = parser.parse_args()

    runner = EvalRunner()
    summaries, bad_cases = runner.run_all(only=args.only)
    print(f"[Eval] Finished. Total bad cases across evaluated baselines: {len(bad_cases)}")
    print(f"[Eval] Results saved under: {runner.output_dir}")


if __name__ == "__main__":
    main()
