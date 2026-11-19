#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 4 补充：原生调优加入并行参数。

在最优 GPU 代价参数基础上，加入 max_parallel_workers_per_gather（0/2/4）
与 parallel_setup_cost / parallel_tuple_cost（默认或 0）组合；
预算与原调优相同：3 rep × 2 轮 × 8 查询。结果：results/stage4/tuning_parallel.json
"""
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

GPU_BEST = {"pg_strom.gpu_setup_cost": 100,
            "pg_strom.gpu_tuple_cost": "0.01",
            "pg_strom.gpu_operator_cost": "0.00015625"}
PARALLEL_FREE = {"parallel_setup_cost": 0, "parallel_tuple_cost": 0}

CONFIGS = {
    "stock": {},
    "gpu_best": dict(GPU_BEST),
    "gpu_best_w0": dict(GPU_BEST, **{"max_parallel_workers_per_gather": 0}),
    "gpu_best_w2": dict(GPU_BEST, **{"max_parallel_workers_per_gather": 2}),
    "gpu_best_w4": dict(GPU_BEST, **{"max_parallel_workers_per_gather": 4}),
    "gpu_best_w2_p0": dict(GPU_BEST, **{"max_parallel_workers_per_gather": 2},
                           **PARALLEL_FREE),
    "gpu_best_w4_p0": dict(GPU_BEST, **{"max_parallel_workers_per_gather": 4},
                           **PARALLEL_FREE),
}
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
    return {"status": "ok", "exec_ms": doc.get("Execution Time"),
            "plan": summary["plan_sha256"][:12],
            "gpu": summary["gpu_nodes"], "workers": summary["workers_launched"]}


def main() -> int:
    env = load_env(ROOT / "configs/server.yaml")
    out = ROOT / "results/stage4" / "tuning_parallel.jsonl"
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
    n, t0 = len(done), time.time()
    print(f"start total={total} done={n}", flush=True)
    with out.open("a", encoding="utf-8") as fh:
        for rnd in range(1, ROUNDS + 1):
            for q in QUERIES:
                for rep in range(1, REPS + 1):
                    order = list(CONFIGS.items())
                    random.Random(f"p{rnd}:{q['id']}:{rep}").shuffle(order)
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
    for name in CONFIGS:
        total_ms, detail = 0.0, {}
        for q in QUERIES:
            vals = [r["exec_ms"] for r in rows
                    if r["config"] == name and r["query"] == q["id"]]
            if vals:
                med = statistics.median(vals)
                detail[q["id"]] = med
                total_ms += med
        per_config[name] = {"total_median_ms": round(total_ms, 1), "per_query": detail}
    best = min(per_config.items(), key=lambda kv: kv[1]["total_median_ms"])
    payload = {"reps": REPS, "rounds": ROUNDS, "n_queries": len(QUERIES),
               "configs": CONFIGS, "per_config": per_config,
               "best_config": best[0], "best_total_median_ms": best[1]["total_median_ms"]}
    (ROOT / "results/stage4/tuning_parallel.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("BEST", best[0], best[1]["total_median_ms"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
