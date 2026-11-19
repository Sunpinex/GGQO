#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 4 补充：显存档新查询（M1–M3）的强解耦基线对照。"""
from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402
from ggqo.plan import summarize  # noqa: E402

REPS = 3
SEED = 20261118
CASES = {
    "M1": ("SELECT count(*) FROM orders o JOIN lineitem l "
           "ON o.o_orderkey = l.l_orderkey", ["orders", "lineitem"]),
    "M2": ("SELECT count(*) FROM part p JOIN partsupp ps "
           "ON p.p_partkey = ps.ps_partkey", ["part", "partsupp"]),
    "M3": ("SELECT count(*) FROM customer c JOIN orders o "
           "ON c.c_custkey = o.o_custkey", ["customer", "orders"]),
}
PLACEMENTS = {
    "cpu": ["SET pg_strom.force_device = 'cpu'"],
    "gpu": ["SET pg_strom.force_device = 'gpu'"],
    "par_off": ["SET max_parallel_workers_per_gather = 0"],
    "fusion_off": ["SET pg_strom.enable_fusion = 'off'"],
}


def run(env, sql, prelude, analyze=True):
    form = "ANALYZE, FORMAT JSON" if analyze else "FORMAT JSON"
    res = run_psql(env, "tpch10", ["SET statement_timeout = '120s'"] + prelude +
                   [f"EXPLAIN ({form}) {sql}"], timeout_s=150)
    if res.rc != 0:
        return {"error": res.err.strip()[:160]}
    doc = json.loads(res.out)[0]
    if not analyze:
        return {"plan": doc["Plan"]}
    summary = summarize(doc["Plan"])
    return {"ms": round(doc["Execution Time"], 1),
            "plan": summary["plan_sha256"][:12]}


def leaves(plan):
    out = []

    def walk(node):
        children = node.get("Plans", []) or []
        rel = node.get("Relation Name")
        if rel and not children:
            out.append(rel)
            return
        for child in children:
            walk(child)
    walk(plan)
    return out


def main() -> int:
    env = load_env(ROOT / "configs/server.yaml")
    tuned = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = ["SET pg_strom.join_order_penalty = 'off'"] + [
        f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()]
    out = {"protocol": {"reps": REPS, "seed": SEED}, "cases": []}
    for qid, (sql, tables) in CASES.items():
        cpu_plan = run(env, sql, ["SET pg_strom.enabled = 'off'"], analyze=False)
        names = leaves(cpu_plan["plan"]) if "plan" in cpu_plan else []
        usable = [r for r in names if r in tables]
        join_order, source = "", "native-structure"
        if len(usable) == len(tables) and sorted(usable) == sorted(tables):
            join_order = ",".join(str(tables.index(r) + 1) for r in usable)
            source = "cpu-plan"
        prefix = [f"SET pg_strom.join_order = '{join_order}'"] if join_order else []
        arms = {"native": base}
        for name, prelude in PLACEMENTS.items():
            arms[name] = base + prefix + prelude
        run(env, sql, arms["native"])
        sequence = [name for name in arms for _ in range(REPS)]
        random.Random(SEED + sum(ord(c) for c in qid)).shuffle(sequence)
        runs = {name: [] for name in arms}
        for name in sequence:
            rec = run(env, sql, arms[name])
            if "ms" in rec:
                runs[name].append(rec["ms"])
        medians = {name: (round(statistics.median(v), 1) if v else None)
                   for name, v in runs.items()}
        cands = {k: v for k, v in medians.items() if k != "native" and v}
        best = min(cands, key=cands.get) if cands else None
        native_ms = medians["native"]
        gap = round(1 - cands[best] / native_ms, 4) if best and native_ms else None
        n0, h0, _ = result_digest(env, "tpch10", sql, base)
        n1, h1, _ = result_digest(env, "tpch10", sql, arms[best]) if best else (None, None, None)
        rec = {"query": qid, "order_source": source, "join_order": join_order,
               "medians": medians, "best_placement": best,
               "native_ms": native_ms, "b4_ms": cands.get(best) if best else None,
               "gap": gap, "result_equal": (h0 == h1 and n0 == n1) if best else None}
        out["cases"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    (ROOT / "results/stage4/memory_b4.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
