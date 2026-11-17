#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 7：并行度决策规则（按预测耗时阈值）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo2.config import load_env  # noqa: E402
from ggqo2.db import run_psql  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
QUERIES = [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 19, 22]
MS_PER_COST = 0.0037


def max_workers(plan) -> int:
    best = int(plan.get("Workers Launched",
                        plan.get("Actual Workers Launched", 0)) or 0)
    for ch in plan.get("Plans", []):
        best = max(best, max_workers(ch))
    return best


def gather_fraction(plan) -> float:
    total = plan.get("Total Cost") or 1.0
    best = 0.0

    def walk(node):
        nonlocal best
        if str(node.get("Node Type", "")).startswith("Gather"):
            child = sum(c.get("Total Cost", 0.0) for c in node.get("Plans", []))
            best = max(best, child / total)
        for c in node.get("Plans", []):
            walk(c)

    walk(plan)
    return best


def run_query(env, sql: str, prelude: list[str], workers: int, timeout=180) -> dict:
    stmts = list(prelude) + [f"SET max_parallel_workers_per_gather = {workers}",
                             f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"]
    res = run_psql(env, "tpch", stmts, timeout_s=timeout)
    if res.rc != 0:
        return {"error": res.err.strip()[:160]}
    doc = json.loads(res.out)[0]
    plan = doc["Plan"]
    return {"ms": doc["Execution Time"], "cost": plan["Total Cost"],
            "workers": max_workers(plan), "gather_fraction": gather_fraction(plan)}


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]

    cases = []
    for q in QUERIES:
        f = QUERY_DIR / f"tpch-{q}.sql"
        if not f.exists():
            f = QUERY_DIR / f"tpch-{q:02d}.sql"
        if not f.exists():
            continue
        sql = f.read_text().strip().rstrip(";")
        t0 = run_query(env, sql, base, 0)
        t2 = run_query(env, sql, base, 2)
        if "error" in t0 or "error" in t2:
            cases.append({"query": q, "skipped": True,
                          "error": t0.get("error") or t2.get("error")})
            continue
        gain = 1.0 - t2["ms"] / t0["ms"]
        speedup_model = 2.5
        predicted_gain = t2["gather_fraction"] * (1.0 - 1.0 / speedup_model)
        cases.append({"query": q,
                      "serial_ms": round(t0["ms"], 2),
                      "parallel_ms": round(t2["ms"], 2),
                      "cost": round(t0["cost"], 2),
                      "gather_fraction": round(t0["gather_fraction"], 4),
                      "predicted_gain": round(predicted_gain, 4),
                      "actual_gain": round(gain, 4),
                      "workers": t2["workers"]})
        print(cases[-1], flush=True)

    usable = [c for c in cases if not c.get("skipped")]
    best = None
    for th in [i / 100 for i in range(0, 51, 5)]:
        tp = sum(1 for c in usable if c["predicted_gain"] >= th and c["actual_gain"] >= 0.05)
        fp = sum(1 for c in usable if c["predicted_gain"] >= th and c["actual_gain"] < 0.05)
        tn = sum(1 for c in usable if c["predicted_gain"] < th and c["actual_gain"] < 0.05)
        fn = sum(1 for c in usable if c["predicted_gain"] < th and c["actual_gain"] >= 0.05)
        acc = (tp + tn) / len(usable) if usable else 0.0
        score = (acc, tp / (tp + fp) if tp + fp else 0.0, th)
        if best is None or score > best[0]:
            best = (score, th, {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
                                "accuracy": round(acc, 3)})

    out = {"threshold_gain": best[1] if best else None,
           "metrics": best[2] if best else {},
           "cases": cases}
    print(json.dumps({k: out[k] for k in ("threshold_gain", "metrics")},
                     ensure_ascii=False, indent=1))
    p = ROOT / "results/stage7"
    p.mkdir(parents=True, exist_ok=True)
    (p / "parallel_rule.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                          encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
