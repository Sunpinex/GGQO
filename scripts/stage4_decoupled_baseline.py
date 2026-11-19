#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 4 补充：强解耦基线（设备无关结构 + 每结构最优放置）。

优先用 CPU-only 计划给出设备无关结构，再用 join_order 固定；对含重复别名
无法用 relid 表达顺序的查询，退化为原生结构，并在结果里注明。
放置取 cpu / gpu / par_off / fusion_off 四种实测最快，与原生比较。
结果：results/stage4/decoupled_baseline.json
"""
from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from stage4_smoke import QUERIES as SMOKE_QUERIES, load_sql  # noqa: E402

from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402
from ggqo.plan import summarize  # noqa: E402

REPS = 3
SEED = 20261118

STRUCTURE = {
    "tpch_q5": (["customer", "orders", "lineitem", "supplier", "nation", "region"], True),
    "tpch_q7": (["supplier", "lineitem", "orders", "customer", "nation"], True),
    "tpch_q8": (["part", "lineitem", "orders", "customer", "supplier", "nation", "region"], True),
    "tpch_q9": ([], False),
    "tpch_q10": (["customer", "orders", "lineitem", "nation"], True),
    "tpch_q16": ([], False),
}
SMOKE = {q["id"]: q for q in SMOKE_QUERIES}
for _qid in STRUCTURE:
    _num = int(_qid.split("_q")[1])
    SMOKE[_qid] = {"id": _qid, "bench": "tpch", "db": "tpch",
                   "file": Path(f"/home/xsy/GGQO/tpchgen/queries/tpch-{_num:02d}.sql")}
M03 = {"id": "M03", "bench": "tpch10", "db": "tpch10", "sql":
       "SELECT count(*) AS n FROM orders o JOIN lineitem l ON o.o_orderkey = l.l_orderkey "
       "WHERE o.o_orderdate >= DATE '1998-11-01' AND o.o_orderdate < DATE '1999-01-01'"}
SMOKE["M03"] = M03
TIER_QUERIES = [("structure", qid) for qid in STRUCTURE] + \
               [("transfer", f"T{i:02d}") for i in (1, 2, 3)] + \
               [("memory", f"M{i:02d}") for i in (1, 2, 3)]

PLACEMENTS = {
    "cpu": ["SET pg_strom.force_device = 'cpu'"],
    "gpu": ["SET pg_strom.force_device = 'gpu'"],
    "par_off": ["SET max_parallel_workers_per_gather = 0"],
    "fusion_off": ["SET pg_strom.enable_fusion = 'off'"],
}


def run(env, q, prelude, analyze=True):
    sql = load_sql(q)
    form = "ANALYZE, FORMAT JSON" if analyze else "FORMAT JSON"
    res = run_psql(env, q["db"], ["SET statement_timeout = '300s'"] + prelude +
                   [f"EXPLAIN ({form}) {sql}"], timeout_s=330)
    if res.rc != 0:
        return {"error": res.err.strip()[:160]}
    doc = json.loads(res.out)[0]
    if not analyze:
        return {"plan": doc["Plan"]}
    summary = summarize(doc["Plan"])
    return {"ms": round(doc["Execution Time"], 1), "plan": summary["plan_sha256"][:12],
            "gpu": summary["gpu_nodes"], "workers": summary["workers_launched"]}


def join_order_from_plan(plan):
    leaves = []

    def walk(node):
        children = node.get("Plans", []) or []
        rel = node.get("Relation Name")
        if rel and not children:
            leaves.append(rel)
            return
        for child in children:
            walk(child)

    walk(plan)
    return leaves


def main() -> int:
    only = set(sys.argv[1:]) or None
    env = load_env(ROOT / "configs/server.yaml")
    tuned = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = ["SET pg_strom.join_order_penalty = 'off'"] + [
        f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()]
    out = {"protocol": {"reps": REPS, "seed": SEED,
                        "structure": "CPU-only 计划的连接顺序，无法表达时退化为原生结构",
                        "placements": list(PLACEMENTS)},
           "cases": []}
    for tier, qid in TIER_QUERIES:
        if only is not None and qid not in only:
            continue
        q = SMOKE[qid]
        if qid in STRUCTURE:
            tables, forceable = STRUCTURE[qid]
        else:
            tables, forceable = ["lineitem", "orders"], True
        join_order, order_source = "", "native-structure"
        if forceable:
            cpu_plan = run(env, q, ["SET pg_strom.enabled = 'off'"], analyze=False)
            names = join_order_from_plan(cpu_plan["plan"]) if "plan" in cpu_plan else []
            usable = [r for r in names if r in tables]
            if len(usable) == len(tables) and sorted(usable) == sorted(tables):
                join_order = ",".join(str(tables.index(r) + 1) for r in usable)
                order_source = "cpu-plan"
            else:
                order_source = "native-structure"
        prefix = ([f"SET pg_strom.join_order = '{join_order}'"]
                  if join_order else [])
        arms = {"native": base}
        for name, prelude in PLACEMENTS.items():
            arms[name] = base + prefix + prelude
        run(env, q, arms["native"])
        sequence = [name for name in arms for _ in range(REPS)]
        random.Random(SEED + sum(ord(c) for c in qid)).shuffle(sequence)
        runs = {name: [] for name in arms}
        errors = []
        for name in sequence:
            rec = run(env, q, arms[name])
            if "ms" in rec:
                runs[name].append(rec)
            else:
                errors.append({"arm": name, "error": rec["error"]})
        medians = {name: (round(statistics.median(r["ms"] for r in rows), 1)
                          if rows else None) for name, rows in runs.items()}
        cands = {k: v for k, v in medians.items() if k != "native" and v}
        best = min(cands, key=cands.get) if cands else None
        native_ms = medians["native"]
        gap = (round(1 - cands[best] / native_ms, 4) if best and native_ms else None)
        equal = None
        if best:
            n0, h0, _ = result_digest(env, q["db"], load_sql(q), base)
            n1, h1, _ = result_digest(env, q["db"], load_sql(q), arms[best])
            equal = (n0 == n1 and h0 == h1)
        rec = {"tier": tier, "query": qid, "db": q["db"],
               "structure_order": join_order, "order_source": order_source,
               "medians": medians, "best_placement": best,
               "native_ms": native_ms, "b4_ms": cands.get(best) if best else None,
               "gap": gap, "result_equal": equal, "errors": errors}
        out["cases"].append(rec)
        print(json.dumps({k: rec[k] for k in
                          ("tier", "query", "order_source", "structure_order",
                           "medians", "best_placement", "gap", "result_equal")},
                         ensure_ascii=False), flush=True)
    (ROOT / "results/stage4").mkdir(parents=True, exist_ok=True)
    name = "decoupled_baseline_partial.json" if only else "decoupled_baseline.json"
    (ROOT / "results/stage4" / name).write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
