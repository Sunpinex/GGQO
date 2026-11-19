#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：B4 强解耦基线。"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
QUERIES = [3, 5, 6, 10, 12, 14, 19]
CONFIGS = {
    "native": [],
    "cpu": ["SET pg_strom.force_device = 'cpu'"],
    "gpu": ["SET pg_strom.force_device = 'gpu'"],
    "par_off": ["SET max_parallel_workers_per_gather = 0"],
    "fusion_off": ["SET pg_strom.enable_fusion = 'off'"],
}


def measure(env, sql, stmts):
    run_psql(env, "tpch", stmts + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
             timeout_s=300)
    vals = []
    for _ in range(3):
        res = run_psql(env, "tpch", stmts +
                       [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=300)
        if res.rc != 0:
            raise RuntimeError(res.err.strip()[:120])
        vals.append(json.loads(res.out)[0]["Execution Time"])
    return round(statistics.median(vals), 1), vals


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    out = {"baseline": "B4", "cases": []}
    for q in QUERIES:
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")
        n0, h0, _ = result_digest(env, "tpch", sql, base)
        cand = {}
        for name, prelude in CONFIGS.items():
            try:
                ms, _ = measure(env, sql, base + prelude)
                cand[name] = ms
            except Exception as exc:
                cand[name] = None
        valid = {k: v for k, v in cand.items() if v}
        best = min(valid, key=lambda k: valid[k]) if valid else None
        b4_ms = valid[best] if best else None
        equal = None
        if best:
            n1, h1, _ = result_digest(env, "tpch", sql, base + CONFIGS[best])
            equal = (n0 == n1 and h0 == h1)
        rec = {"query": q, "native_ms": cand.get("native"),
               "b4_ms": b4_ms, "b4_config": best, "candidates": cand,
               "delta_pct": round((b4_ms / cand["native"] - 1) * 100, 2)
               if b4_ms and cand.get("native") else None,
               "result_equal": equal}
        out["cases"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    p = ROOT / "results/stage11"
    p.mkdir(parents=True, exist_ok=True)
    (p / "b4_baseline.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
