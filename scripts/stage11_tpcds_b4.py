#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：TPC-DS 19 条查询的 B4 强解耦对照。"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402

SRC = Path(__file__).resolve().parent.parent / "data" / "tpcds_queries"
CONFIGS = {
    "native": [],
    "cpu": ["SET pg_strom.force_device = 'cpu'"],
    "gpu": ["SET pg_strom.force_device = 'gpu'"],
    "par_off": ["SET max_parallel_workers_per_gather = 0"],
    "fusion_off": ["SET pg_strom.enable_fusion = 'off'"],
}


def rewrite(sql):
    return re.sub(r"([+-])\s+([0-9]+)\s+days", r"\1 interval '\2 days'", sql,
                  flags=re.I).strip().rstrip(";")


def measure(env, sql, stmts):
    vals = []
    for _ in range(3):
        res = run_psql(env, "tpcds", stmts +
                       [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=600)
        if res.rc != 0:
            raise RuntimeError(res.err.strip()[:100])
        vals.append(json.loads(res.out)[0]["Execution Time"])
    return round(statistics.median(vals), 1)


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    run = json.loads((ROOT / "results/exp6_independent/tpcds_run.json").read_text())
    names = [c["query"] for c in run["cases"]]
    out = {"cases": []}
    for name in names:
        sql = rewrite((SRC / f"{name}.sql").read_text())
        base = ["SET statement_timeout='300s'"]
        n0, h0, _ = result_digest(env, "tpcds", sql, base)
        cand = {}
        for cfg, prelude in CONFIGS.items():
            try:
                cand[cfg] = measure(env, sql, base + prelude)
            except Exception:
                cand[cfg] = None
        valid = {k: v for k, v in cand.items() if v}
        best = min(valid, key=lambda k: valid[k]) if valid else None
        b4 = valid[best] if best else None
        equal = None
        if best:
            n1, h1, _ = result_digest(env, "tpcds", sql, base + CONFIGS[best])
            equal = (n0 == n1 and h0 == h1)
        rec = {"query": name, "native_ms": cand.get("native"), "b4_ms": b4,
               "b4_config": best, "candidates": cand,
               "b4_delta_pct": round((b4 / cand["native"] - 1) * 100, 2)
               if b4 and cand.get("native") else None,
               "result_equal": equal}
        out["cases"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    (ROOT / "results/exp6_independent/tpcds_b4.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
