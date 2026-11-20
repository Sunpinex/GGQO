#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 7：并行规则的三次重复测量与阈值重标定。"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
QUERIES = [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 19, 22]
HOLDOUT = [1, 6, 11, 15, 19]


def qfile(q):
    for name in (f"tpch-{q}.sql", f"tpch-{q:02d}.sql"):
        p = QUERY_DIR / name
        if p.exists():
            return p
    return None


def max_workers(plan):
    best = int(plan.get("Workers Launched",
                        plan.get("Actual Workers Launched",
                                 plan.get("Workers Planned", 0))) or 0)
    for c in plan.get("Plans", []):
        best = max(best, max_workers(c))
    return best


def node_types(plan, acc=None):
    acc = {} if acc is None else acc
    t = str(plan.get("Node Type"))
    acc[t] = acc.get(t, 0) + 1
    for c in plan.get("Plans", []):
        node_types(c, acc)
    return acc


def explain_plan(env, sql, prelude, workers):
    res = run_psql(env, "tpch", list(prelude) +
                   [f"SET max_parallel_workers_per_gather = {workers}",
                    f"EXPLAIN (FORMAT JSON) {sql}"], timeout_s=180)
    if res.rc != 0:
        raise RuntimeError(res.err[:120])
    return json.loads(res.out)[0]["Plan"]


def max_rel_rows(plan):
    best = 0
    def walk(n):
        nonlocal best
        if n.get("Relation Name"):
            best = max(best, n.get("Plan Rows", 0))
        for c in n.get("Plans", []):
            walk(c)
    walk(plan)
    return best


def run_ms(env, sql, prelude, workers, reps=3):
    vals = []
    for _ in range(reps):
        res = run_psql(env, "tpch", list(prelude) +
                       [f"SET max_parallel_workers_per_gather = {workers}",
                        f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=240)
        if res.rc != 0:
            raise RuntimeError(res.err[:120])
        vals.append(json.loads(res.out)[0]["Execution Time"])
    return statistics.median(vals)


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/exp1_structure_gap/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    cases = []
    for q in QUERIES:
        f = qfile(q)
        if not f:
            continue
        sql = f.read_text().strip().rstrip(";")
        try:
            serial_ms = run_ms(env, sql, base, 0)
            par_ms = run_ms(env, sql, base, 2)
            sp = explain_plan(env, sql, base, 0)
            pp = explain_plan(env, sql, base, 2)
            mr = max_rel_rows(sp)
            cases.append({"query": q, "serial_ms": round(serial_ms, 1),
                          "parallel_ms": round(par_ms, 1),
                          "actual_gain": round(1 - par_ms / serial_ms, 4),
                          "max_rel_rows": mr,
                          "workers_serial": max_workers(sp),
                          "workers_parallel": max_workers(pp),
                          "nodes_serial": node_types(sp),
                          "nodes_parallel": node_types(pp)})
            print(cases[-1], flush=True)
        except Exception as exc:
            cases.append({"query": q, "skipped": str(exc)[:120]})

    usable = [c for c in cases if "skipped" not in c]
    train = [c for c in usable if c["query"] not in HOLDOUT]
    hold = [c for c in usable if c["query"] in HOLDOUT]

    def best_threshold(subset):
        vals = sorted({c["max_rel_rows"] for c in subset})
        ths = [(a + b) / 2 for a, b in zip(vals, vals[1:])] or [0]
        best = None
        for th in ths:
            acc = sum(1 for c in subset
                      if (c["max_rel_rows"] >= th) == (c["actual_gain"] >= 0.05)) / len(subset)
            cand = (acc, th)
            if best is None or cand > best:
                best = cand
        return best

    train_acc, th = best_threshold(train)
    hold_correct = sum(1 for c in hold
                       if (c["max_rel_rows"] >= th) == (c["actual_gain"] >= 0.05))
    chosen = sum(c["parallel_ms"] if c["max_rel_rows"] >= th else c["serial_ms"] for c in usable)
    serial = sum(c["serial_ms"] for c in usable)
    par = sum(c["parallel_ms"] for c in usable)
    out = {"threshold": th, "train_accuracy": round(train_acc, 3),
           "holdout_accuracy": round(hold_correct / max(1, len(hold)), 3),
           "holdout_n": len(hold),
           "serial_ms": round(serial, 1), "parallel_ms": round(par, 1),
           "rule_ms": round(chosen, 1),
           "rule_vs_serial_pct": round((chosen / serial - 1) * 100, 2),
           "rule_vs_parallel_pct": round((chosen / par - 1) * 100, 2),
           "cases": cases}
    print(json.dumps({k: out[k] for k in out if k != "cases"}, ensure_ascii=False, indent=1))
    p = ROOT / "results/exp3_injection"
    p.mkdir(parents=True, exist_ok=True)
    (p / "parallel_repeat.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                           encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
