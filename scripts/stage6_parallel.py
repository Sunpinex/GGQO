#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：并行度定价。"""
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

TABLES = ["partsupp", "orders", "lineitem"]
WORKERS = [0, 1, 2, 4, 8]
REPS = 3


def measure(env, prelude, sql):
    vals, launched = [], []
    for _ in range(REPS):
        res = run_psql(env, "tpch", prelude + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                       timeout_s=180)
        if res.rc != 0:
            return {"error": res.err.strip()[:120]}
        doc = json.loads(res.out)[0]
        vals.append(doc.get("Execution Time"))
        launched.append(summarize(doc["Plan"])["workers_launched"])
    return {"ms": round(statistics.median(vals), 3),
            "workers": int(statistics.median(launched))}


def fit_amdahl(points):
    """points: [(w, speedup)], w>=1；拟合串行比例 f。"""
    ws = np.array([p[0] for p in points], dtype=float)
    ss = np.array([p[1] for p in points], dtype=float)
    best = None
    for f in np.linspace(0.0, 0.99, 100):
        pred = 1.0 / (f + (1.0 - f) / ws)
        err = float(np.mean((pred - ss) ** 2))
        if best is None or err < best[0]:
            best = (err, float(f))
    return {"serial_fraction": round(best[1], 3), "mse": round(best[0], 6)}


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    out = {"tables": {}}

    for table in TABLES:
        sql = f"SELECT count(*) FROM {table}"
        out["tables"][table] = {}
        for mode in ("cpu", "gpu"):
            rows = {}
            for w in WORKERS:
                prelude = [f"SET max_parallel_workers_per_gather = {w}"]
                if mode == "cpu":
                    prelude.append("SET pg_strom.enabled = off")
                else:
                    prelude.append("SET pg_strom.force_device = 'gpu'")
                rows[str(w)] = measure(env, prelude, sql)
            base = rows["0"].get("ms")
            points = []
            for w in WORKERS[1:]:
                entry = rows[str(w)]
                if entry.get("ms") and base:
                    entry["speedup"] = round(base / entry["ms"], 3)
                    points.append((entry["workers"] or 1, entry["speedup"]))
            if points:
                rows["fit"] = fit_amdahl(points)
            out["tables"][table][mode] = rows
            print(table, mode, rows.get("fit"), flush=True)

    p = ROOT / "results" / "exp2_cost_model" / "parallel.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
