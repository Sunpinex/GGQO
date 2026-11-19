#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 4：原生 PG-Strom 参数调优（预算 B：13 组 × 3 rep × 2 轮 × 8 查询）。"""
from __future__ import annotations

import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from stage4_smoke import QUERIES, load_sql  # noqa: E402

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402
from ggqo.plan import summarize  # noqa: E402

CONFIGS = [("stock", {})]
for setup in (0, 100, 1000):
    for tup in ("0.01", "0.05"):
        for oper in ("0.00015625", "0.001"):
            CONFIGS.append((
                f"s{setup}_t{tup}_o{oper}",
                {
                    "pg_strom.gpu_setup_cost": setup,
                    "pg_strom.gpu_tuple_cost": tup,
                    "pg_strom.gpu_operator_cost": oper,
                },
            ))

REPS = 3
ROUNDS = 2


def run_one(env, q, gucs):
    sql = load_sql(q)
    prelude = ["SET statement_timeout = '300s'"]
    for key, value in gucs.items():
        prelude.append(f"SET {key} = {value}")
    res = run_psql(env, q["db"], prelude + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                   timeout_s=330)
    if res.rc != 0:
        return {"status": "error", "error": res.err.strip()[:200]}
    doc = json.loads(res.out)[0]
    summary = summarize(doc["Plan"])
    return {
        "status": "ok",
        "exec_ms": doc.get("Execution Time"),
        "plan": summary["plan_sha256"][:12],
        "gpu": summary["gpu_nodes"],
        "workers": summary["workers_launched"],
    }


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    out = ROOT / "results" / "exp1_structure_gap" / "tuning.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add((rec["query"], rec["config"], rec["round"], rec["rep"]))

    total = len(QUERIES) * len(CONFIGS) * REPS * ROUNDS
    n = len(done)
    t0 = time.time()
    print(f"start total={total} done={n}", flush=True)

    with out.open("a", encoding="utf-8") as fh:
        for rnd in range(1, ROUNDS + 1):
            for q in QUERIES:
                for rep in range(1, REPS + 1):
                    order = list(CONFIGS)
                    random.Random(f"{rnd}:{q['id']}:{rep}").shuffle(order)
                    for name, gucs in order:
                        key = (q["id"], name, rnd, rep)
                        if key in done:
                            continue
                        rec = {"query": q["id"], "config": name,
                               "round": rnd, "rep": rep}
                        rec.update(run_one(env, q, gucs))
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        n += 1
                        if n % 50 == 0:
                            print(f"progress {n}/{total} elapsed={time.time()-t0:.0f}s",
                                  flush=True)

    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()
            if l.strip() and json.loads(l).get("status") == "ok"]
    per_config = {}
    for name, _ in CONFIGS:
        total_ms = 0.0
        detail = {}
        for q in QUERIES:
            vals = [r["exec_ms"] for r in rows
                    if r["config"] == name and r["query"] == q["id"]]
            if vals:
                med = statistics.median(vals)
                detail[q["id"]] = med
                total_ms += med
        per_config[name] = {"total_median_ms": round(total_ms, 1), "per_query": detail}
    best = min(per_config.items(), key=lambda kv: kv[1]["total_median_ms"])
    payload = {
        "budget": "B",
        "reps": REPS,
        "rounds": ROUNDS,
        "n_queries": len(QUERIES),
        "configs": {name: gucs for name, gucs in CONFIGS},
        "per_config": per_config,
        "best_config": best[0],
        "best_total_median_ms": best[1]["total_median_ms"],
    }
    summ = ROOT / "results" / "exp1_structure_gap" / "tuning_summary.json"
    summ.parent.mkdir(parents=True, exist_ok=True)
    summ.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("BEST", best[0], best[1]["total_median_ms"], flush=True)
    print("DONE", len(rows), "ok rows", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
