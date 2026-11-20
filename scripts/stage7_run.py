#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 7：统一注入入口（宿主侧模型定价版）。

同一并行度下比较原生代价与模型代价，记录计划、耗时与回退。
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.costmodel import MODEL_VERSION, parallel_workers  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
TABLES = ["region", "nation", "supplier", "customer", "part", "partsupp", "orders", "lineitem"]


def tables_of(sql: str) -> list[str]:
    low = sql.lower()
    found = sorted(((low.find(t), t) for t in TABLES if low.find(t) >= 0))
    return [t for _pos, t in found]


def gpu_count(node) -> int:
    n = 1 if "GPU" in " ".join(k for k in node if isinstance(k, str)) else 0
    return n + sum(gpu_count(c) for c in node.get("Plans", []))


def max_workers(node) -> int:
    best = int(node.get("Workers Launched", node.get("Actual Workers Launched", 0)) or 0)
    for c in node.get("Plans", []):
        best = max(best, max_workers(c))
    return best


def node_types(node, acc=None):
    acc = {} if acc is None else acc
    t = str(node.get("Node Type"))
    acc[t] = acc.get(t, 0) + 1
    for c in node.get("Plans", []):
        node_types(c, acc)
    return acc


def max_rel_rows(node) -> float:
    best = 0.0
    if node.get("Relation Name"):
        best = max(best, node.get("Plan Rows", 0))
    for c in node.get("Plans", []):
        best = max(best, max_rel_rows(c))
    return best


def costs_finite(node) -> bool:
    cost = node.get("Total Cost", 0.0)
    if not math.isfinite(cost) or cost < 0:
        return False
    return all(costs_finite(c) for c in node.get("Plans", []))


def run(env, sql, prelude, workers, model, reps):
    stmts = list(prelude) + [f"SET max_parallel_workers_per_gather = {workers}"]
    if model:
        stmts.append("SET pg_strom.model_costs = 'on'")
    times, plan = [], None
    for _ in range(reps):
        res = run_psql(env, "tpch", stmts + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                       timeout_s=240)
        if res.rc != 0:
            raise RuntimeError(res.err.strip()[:160])
        doc = json.loads(res.out)[0]
        plan = doc["Plan"]
        if not costs_finite(plan):
            raise RuntimeError("non-finite plan cost")
        times.append(doc["Execution Time"])
    return {"ms": round(statistics.median(times), 1),
            "cost": round(plan["Total Cost"], 2),
            "gpu_nodes": gpu_count(plan),
            "workers": max_workers(plan),
            "nodes": node_types(plan)}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="1,3,4,5,6,7,8,9,10,11,12,13,14,15,16,19,22")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--simulate-failure", action="store_true",
                    help="首个查询在模型路径前抛出异常，用于验证回退")
    ap.add_argument("--out", default="entry_runs.json")
    args = ap.parse_args()
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/exp1_structure_gap/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]

    out = {"model_version": MODEL_VERSION, "reps": args.reps, "runs": []}
    first = True
    for q in [int(x) for x in args.queries.split(",")]:
        f = QUERY_DIR / f"tpch-{q}.sql"
        if not f.exists():
            f = QUERY_DIR / f"tpch-{q:02d}.sql"
        if not f.exists():
            continue
        sql = f.read_text().strip().rstrip(";")
        tabs = tables_of(sql)
        serial_plan = json.loads(
            run_psql(env, "tpch",
                     base + ["SET max_parallel_workers_per_gather = 0",
                             f"EXPLAIN (FORMAT JSON) {sql}"],
                     timeout_s=120).out)[0]["Plan"]
        feature = max_rel_rows(serial_plan)
        workers = parallel_workers(feature)
        rec = {"query": q, "tables": tabs, "max_rel_rows": feature, "workers": workers}
        try:
            native = run(env, sql, base, workers, False, args.reps)
            if args.simulate_failure and first:
                first = False
                raise RuntimeError("simulated model failure")
            first = False
            model = run(env, sql, base, workers, True, args.reps)
            rec.update({"native": native, "model": model,
                        "delta_pct": round((model["ms"] / native["ms"] - 1) * 100, 2),
                        "plan_changed": native["gpu_nodes"] != model["gpu_nodes"]})
        except Exception as exc:
            rec["fallback"] = str(exc)[:160]
            try:
                rec["native"] = run(env, sql, base, workers, False, args.reps)
            except Exception as exc2:
                rec["error"] = str(exc2)[:160]
        out["runs"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    ok = [r for r in out["runs"] if "model" in r]
    fb = [r for r in out["runs"] if "fallback" in r]
    out["summary"] = {
        "n": len(out["runs"]), "compared": len(ok), "fallback": len(fb),
        "fallback_rate": round(len(fb) / max(1, len(out["runs"])), 3),
        "median_delta_pct": round(statistics.median([r["delta_pct"] for r in ok]), 2) if ok else None,
        "plan_changed": sum(1 for r in ok if r["plan_changed"]),
    }
    print(json.dumps(out["summary"], ensure_ascii=False, indent=1))
    p = ROOT / "results/exp3_injection"
    p.mkdir(parents=True, exist_ok=True)
    (p / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                              encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
