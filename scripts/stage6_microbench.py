#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：单算子微基准（扫描与连接）。"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402
from ggqo.plan import summarize  # noqa: E402

TABLES = ["region", "nation", "supplier", "customer", "partsupp", "orders", "lineitem"]
JOIN_SQL = ("SELECT count(*) FROM lineitem l JOIN orders o "
            "ON l.l_orderkey = o.o_orderkey")
REPS = 3


def rows_of(env, table):
    res = run_psql(env, "tpch", [f"SELECT count(*) FROM {table}"])
    return int(res.out.strip())


def measure(env, prelude, sql):
    vals, providers = [], []
    for _ in range(REPS):
        res = run_psql(env, "tpch", prelude + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                       timeout_s=120)
        if res.rc != 0:
            return {"error": res.err.strip()[:120]}
        doc = json.loads(res.out)[0]
        vals.append(doc.get("Execution Time"))
        providers.append(summarize(doc["Plan"])["gpu_nodes"])
    return {"ms": round(statistics.median(vals), 3), "gpu_nodes": providers}


def fit(rows, times):
    x = np.array(rows, dtype=float)
    y = np.array(times, dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    return {"startup_ms": round(float(intercept), 4),
            "ms_per_mrow": round(float(slope) * 1e6, 4),
            "rows_per_ms": round(float(1.0 / slope) if slope else 0.0, 1)}


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    out = {"tables": {}, "fit": {}, "join": {}}

    for table in TABLES:
        rows = rows_of(env, table)
        sql = f"SELECT count(*) FROM {table}"
        cpu = measure(env, ["SET pg_strom.enabled = off",
                            "SET max_parallel_workers_per_gather = 0"], sql)
        gpu = measure(env, ["SET pg_strom.force_device = 'gpu'",
                            "SET max_parallel_workers_per_gather = 0"], sql)
        out["tables"][table] = {"rows": rows, "cpu": cpu, "gpu": gpu}
        print(table, rows, cpu, gpu, flush=True)

    for mode in ("cpu", "gpu"):
        points = []
        for t in TABLES:
            entry = out["tables"][t][mode]
            if not entry.get("ms"):
                continue
            if mode == "gpu" and not all(n > 0 for n in entry.get("gpu_nodes", [])):
                continue
            points.append((out["tables"][t]["rows"], entry["ms"]))
        if len(points) >= 2:
            out["fit"][mode] = fit([p[0] for p in points], [p[1] for p in points])

    cpu_join = measure(env, ["SET pg_strom.enabled = off",
                             "SET max_parallel_workers_per_gather = 0"], JOIN_SQL)
    gpu_join = measure(env, ["SET pg_strom.force_device = 'gpu'",
                             "SET max_parallel_workers_per_gather = 0"], JOIN_SQL)
    out["join"] = {"sql": JOIN_SQL, "cpu": cpu_join, "gpu": gpu_join}

    p = ROOT / "results" / "exp2_cost_model" / "microbench.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["fit"], ensure_ascii=False))
    print("join", out["join"])
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
