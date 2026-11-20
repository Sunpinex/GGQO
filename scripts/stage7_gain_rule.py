#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 7 补充：按方案 §4.9 的收益阈值规则重做并行度决策。

对每条查询用阶段 6 模型给串行与并行计划定价，收益 = 1 - 并行/串行；
在训练集上标定 θ，留出集验证，与现有表大小规则比较。
结果：results/stage7/gain_rule.json
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
PARALLEL = {"A": 7.9, "b": 0.14}
CPU_JOIN_FACTOR = 2.38
HOLDOUT = {1, 6, 11, 15, 19}


def factor(workers: int) -> float:
    if workers <= 0:
        return 1.0
    return 1.0 + PARALLEL["A"] * (1.0 - math.exp(-PARALLEL["b"] * workers))


def scan_ms_gpu(rows: float) -> float:
    return 6.133 + 0.000943 * rows ** 0.735


def scan_ms_cpu(rows: float, workers: int) -> float:
    base = 0.54 + rows / 1e6 * 115.43
    return base / factor(workers) if workers > 0 else base


def join_ms_gpu(mib: float) -> float:
    return 98.29 + 5.09 * mib


def join_ms_cpu(mib: float, workers: int) -> float:
    base = CPU_JOIN_FACTOR * (98.29 + 5.09 * mib)
    return base / factor(workers) if workers > 0 else base


def parse_buffer(text: str) -> float:
    match = re.match(r"\s*([0-9.]+)\s*(B|KB|MB|GB)", str(text))
    if not match:
        return 0.0
    scale = {"B": 1, "KB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3}[match.group(2)]
    return float(match.group(1)) * scale / (1024.0 ** 2)


def work_items(plan):
    """把计划拆成可按设备定价的工作项：(kind, 参数)。"""
    items = []
    stack = [plan]
    while stack:
        node = stack.pop()
        children = node.get("Plans", []) or []
        buffer_mib = None
        for key, value in node.items():
            if "GpuJoin buffer usage" in key:
                buffer_mib = parse_buffer(value)
        ntype = str(node.get("Node Type", ""))
        provider = str(node.get("Custom Plan Provider", ""))
        if buffer_mib is not None:
            items.append(("gpu_join", buffer_mib))
        elif ntype in ("Hash Join", "Merge Join", "Nested Loop"):
            inner = children[1] if len(children) > 1 else (children[0] if children else None)
            if inner is not None:
                mib = (float(inner.get("Plan Rows", 1))
                       * max(8.0, float(inner.get("Plan Width", 8)) + 32)
                       / (1024.0 ** 2))
                items.append(("cpu_join", mib))
        if node.get("Relation Name") and not children:
            rows = float(node.get("Plan Rows", 1))
            items.append(("gpu_scan" if provider.startswith("Gpu") else "cpu_scan", rows))
        stack.extend(children)
    return items


def total_ms(items, workers: int) -> float:
    total = 0.0
    for kind, value in items:
        if kind == "gpu_scan":
            total += scan_ms_gpu(value)
        elif kind == "cpu_scan":
            total += scan_ms_cpu(value, workers)
        elif kind == "gpu_join":
            total += join_ms_gpu(value)
        else:
            total += join_ms_cpu(value, workers)
    return total


def main() -> int:
    env = load_env(ROOT / "configs/server.yaml")
    tuned = json.loads((ROOT / "results/exp1_structure_gap/tuning_summary.json").read_text())
    base = ["SET statement_timeout = '300s'",
            "SET max_parallel_workers_per_gather = 0"] + [
        f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()]
    ref = json.loads((ROOT / "results/exp3_injection/parallel_repeat.json").read_text())
    labels = {c["query"]: c for c in ref["cases"]}
    out = {"theta_grid": [], "cases": []}
    rows = []
    for q, case in sorted(labels.items()):
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")
        res = run_psql(env, "tpch", base + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                       timeout_s=330)
        if res.rc != 0:
            print("skip", q, res.err.strip()[:100])
            continue
        doc = json.loads(res.out)[0]
        items = work_items(doc["Plan"])
        cost0 = total_ms(items, 0)
        cost2 = total_ms(items, 2)
        gain = 1.0 - cost2 / cost0 if cost0 else 0.0
        rec = {"query": q,
               "items": {kind: sum(1 for i in items if i[0] == kind)
                         for kind in ("gpu_scan", "cpu_scan", "gpu_join", "cpu_join")},
               "model_cost_serial": round(cost0, 1),
               "model_cost_parallel": round(cost2, 1),
               "model_gain": round(gain, 4),
               "actual_gain": case["actual_gain"],
               "serial_ms": case["serial_ms"], "parallel_ms": case["parallel_ms"],
               "holdout": q in HOLDOUT}
        rows.append(rec)
        out["cases"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    # θ 标定：训练集准确率最高者，平手取更小的 θ
    best = None
    for i in range(0, 21):
        theta = i * 0.005
        def pick(r):
            return 2 if r["model_gain"] >= theta else 0
        train = [r for r in rows if not r["holdout"]]
        hold = [r for r in rows if r["holdout"]]
        def acc(records):
            if not records:
                return None
            ok = sum(1 for r in records
                     if (pick(r) == 2) == (r["actual_gain"] > 0))
            return round(ok / len(records), 4)
        def total(records):
            return round(sum(r["parallel_ms"] if pick(r) == 2 else r["serial_ms"]
                             for r in records), 1)
        item = {"theta": theta, "train_accuracy": acc(train),
                "holdout_accuracy": acc(hold),
                "total_ms_train": total(train), "total_ms_holdout": total(hold)}
        out["theta_grid"].append(item)
        key = (item["train_accuracy"] or 0, -(item["total_ms_train"] or 0))
        if best is None or key > best[0]:
            best = (key, item)
    out["chosen_theta"] = best[1] if best else None
    (ROOT / "results/exp3_injection").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/exp3_injection/gain_rule.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if best:
        print("chosen", json.dumps(best[1], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
