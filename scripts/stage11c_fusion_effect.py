#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11c：融合边界标定（融合开/关的耗时与工作集）。

固定设备（全 GPU）、升序、串行，逐查询测融合开与关：
首跑一次取计划，随后各三次中位；开/关顺序按固定种子随机。
结果：results/stage11b/fusion_effect.json
"""
from __future__ import annotations

import json
import random
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env
from ggqo.db import run_psql

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
CASES = {
    3: ["customer", "orders", "lineitem"],
    5: ["customer", "orders", "lineitem", "supplier", "nation", "region"],
    6: ["lineitem"],
    10: ["customer", "orders", "lineitem", "nation"],
    12: ["lineitem", "orders"],
    14: ["lineitem", "part"],
    19: ["part", "lineitem"],
}
SEQ = 20261118


def buffer_bytes(plan):
    total = 0
    stack = [plan]
    while stack:
        node = stack.pop()
        for key, value in node.items():
            if "GpuJoin buffer usage" in key:
                match = re.match(r"\s*([0-9.]+)\s*(MB|KB|GB)", str(value))
                if match:
                    scale = {"KB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3}[match.group(2)]
                    total += int(float(match.group(1)) * scale)
        stack.extend(node.get("Plans", []) or [])
    return total


def main() -> int:
    env = load_env(ROOT / "configs/server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    out = {"note": "固定全 GPU、升序、串行；融合开/关对比", "cases": []}
    for q, tables in CASES.items():
        n = len(tables)
        scan = ";".join(f"scan:{i + 1}=gpu" for i in range(n))
        joins = ";".join("join:" + ",".join(str(k + 1) for k in range(i + 1)) + "=gpu"
                         for i in range(1, n))
        common = base + [
            f"SET pg_strom.device_map = '{scan + ';' + joins if joins else scan}'",
            f"SET pg_strom.join_order = '{','.join(str(i + 1) for i in range(n))}'",
            "SET max_parallel_workers_per_gather = 0",
            "SET pg_strom.enable_gpupreagg = 'on'",
        ]
        relids = ",".join(str(i + 1) for i in range(n))
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")
        arms = ["on", "off"]
        random.Random(SEQ + q).shuffle(arms)
        rec = {"query": q, "tables": n, "relids": relids, "order": arms, "arms": {}}
        for arm in arms:
            stmts = common + [f"SET pg_strom.fusion_map = '{relids}={arm}'"]
            warm = run_psql(env, "tpch", stmts + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                            timeout_s=300)
            if warm.rc != 0:
                rec["arms"][arm] = {"error": warm.err.strip()[:160]}
                continue
            plan = json.loads(warm.out)[0]["Plan"]
            vals = []
            for _ in range(3):
                res = run_psql(env, "tpch", stmts +
                               [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=300)
                if res.rc != 0:
                    vals = []
                    break
                vals.append(json.loads(res.out)[0]["Execution Time"])
            nodes = []
            stack = [plan]
            while stack:
                node = stack.pop()
                nodes.append(node.get("Node Type"))
                stack.extend(node.get("Plans", []) or [])
            rec["arms"][arm] = {
                "ms_median": round(statistics.median(vals), 1) if vals else None,
                "ms_runs": [round(v, 1) for v in vals],
                "work_set_bytes": buffer_bytes(plan),
                "fused": any("GpuPreAgg" in str(t) for t in nodes),
                "nodes": nodes[:8],
            }
        on = rec["arms"].get("on", {}).get("ms_median")
        off = rec["arms"].get("off", {}).get("ms_median")
        rec["ratio_on_over_off"] = round(on / off, 4) if on and off else None
        rec["ws_ratio_on_over_off"] = (
            round(rec["arms"]["on"]["work_set_bytes"] / rec["arms"]["off"]["work_set_bytes"], 4)
            if rec["arms"].get("on", {}).get("work_set_bytes")
            and rec["arms"].get("off", {}).get("work_set_bytes") else None)
        out["cases"].append(rec)
        print(json.dumps({"query": q, "on": on, "off": off,
                          "ratio": rec["ratio_on_over_off"],
                          "ws_ratio": rec["ws_ratio_on_over_off"]},
                         ensure_ascii=False), flush=True)
    (ROOT / "results/stage11b").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/stage11b/fusion_effect.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
