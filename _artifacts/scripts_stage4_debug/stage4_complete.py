#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 4 补齐：构建侧大小、传输字节、TPC-H 强解耦基线。"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from stage4_smoke import QUERIES, load_sql  # noqa: E402

from ggqo2.config import load_env  # noqa: E402
from ggqo2.db import run_psql  # noqa: E402
from ggqo2.plan import summarize  # noqa: E402

TIER = {"ds_q77": "structure", "ds_q72": "structure", "ds_q29": "structure",
        "T01": "transfer", "T02": "transfer", "T03": "transfer",
        "M01": "memory", "M02": "memory"}

VRAM_GIB = 47.37
BUILD_LIMIT = 0.75 * VRAM_GIB


def walk(node):
    yield node
    for child in node.get("Plans", []) or []:
        yield from walk(child)


def build_side_bytes(root):
    best = 0
    for node in walk(root):
        if node.get("Node Type") == "Hash Join":
            for child in node.get("Plans", []) or []:
                if child.get("Node Type") == "Hash":
                    rows = (child.get("Actual Rows") or 0) * (child.get("Actual Loops") or 1)
                    best = max(best, int(rows * (child.get("Plan Width") or 0)))
        prov = node.get("Custom Plan Provider")
        if prov == "GpuPreAgg" and (node.get("GPU Join Quals [1]") is not None):
            children = node.get("Plans", []) or []
            if children:
                child = children[0]
                rows = (child.get("Actual Rows") or 0) * (child.get("Actual Loops") or 1)
                best = max(best, int(rows * (child.get("Plan Width") or 0)))
    return best


def transfer_bytes(root):
    total = 0
    for node in walk(root):
        if node.get("Node Type") in ("CTE Scan", "Materialize"):
            rows = (node.get("Actual Rows") or 0) * (node.get("Actual Loops") or 1)
            total += int(rows * (node.get("Plan Width") or 0))
    return total


def plan(env, db, prelude, sql, analyze=True):
    stmt = f"EXPLAIN ({'ANALYZE, ' if analyze else ''}FORMAT JSON) {sql}"
    res = run_psql(env, db, prelude + [stmt], timeout_s=330)
    if res.rc != 0:
        raise RuntimeError(res.err.strip()[:200])
    return json.loads(res.out)[0]


def measure_ms(env, db, prelude, sql, reps=2):
    vals = []
    for _ in range(reps):
        doc = plan(env, db, prelude, sql, analyze=True)
        vals.append(doc.get("Execution Time"))
    return statistics.median(vals)


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuned = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    best_gucs = tuned["configs"][tuned["best_config"]]
    tuned_prelude = ["SET statement_timeout = '300s'"] + [f"SET {k} = {v}" for k, v in best_gucs.items()]

    out = {}
    for q in QUERIES:
        sql = load_sql(q)
        doc = plan(env, q["db"], tuned_prelude, sql, analyze=True)
        b = build_side_bytes(doc["Plan"])
        t = transfer_bytes(doc["Plan"])
        out[q["id"]] = {
            "tier": TIER[q["id"]],
            "build_side_bytes": b,
            "build_side_gib": round(b / (1 << 30), 3),
            "vram_ratio": round(b / (VRAM_GIB * (1 << 30)), 4),
            "memory_tier_trigger": b > BUILD_LIMIT * (1 << 30),
            "transfer_bytes": t,
            "transfer_mib": round(t / (1 << 20), 2),
        }
        print(q["id"], out[q["id"]], flush=True)

    # TPC-H 两表查询的强解耦基线：先按 CPU-only 代价选顺序，再选最好放置
    decoupled = {}
    for qid in ("T01", "T02", "T03"):
        q = next(x for x in QUERIES if x["id"] == qid)
        sql = load_sql(q)
        variants = {
            "lineitem_first": sql,
            "orders_first": sql.replace("FROM lineitem l JOIN orders o", "FROM orders o JOIN lineitem l"),
        }
        costs = {}
        for name, text in variants.items():
            doc = plan(env, q["db"], ["SET pg_strom.enabled = off", "SET join_collapse_limit = 1"], text, analyze=False)
            costs[name] = doc["Plan"].get("Total Cost")
        chosen = min(costs, key=lambda k: costs[k])
        text = variants[chosen]
        placements = {
            "native": [],
            "cpu": ["SET pg_strom.force_device = 'cpu'"],
            "map_scan1_cpu": ["SET pg_strom.device_map = 'scan:1=cpu'"],
            "par_off": ["SET max_parallel_workers_per_gather = 0"],
        }
        times = {}
        for name, prelude in placements.items():
            times[name] = measure_ms(env, q["db"],
                                     ["SET join_collapse_limit = 1"] + prelude, text)
        best_name = min(times, key=lambda k: times[k])
        decoupled[qid] = {
            "cpu_costs": costs, "chosen_order": chosen,
            "placement_times": times, "best_placement": best_name,
            "best_ms": times[best_name],
        }
        print("decoupled", qid, decoupled[qid], flush=True)

    payload = {"metrics": out, "decoupled_tpch": decoupled,
               "vram_gib": VRAM_GIB, "build_limit_gib": round(BUILD_LIMIT, 2)}
    path = ROOT / "results" / "stage4" / "completion.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("written", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
