#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：并行度单列。"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402
from ggqo.representation import QueryGraph  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
TABLES = {
    3: ["customer", "orders", "lineitem"],
    6: ["lineitem"],
    10: ["customer", "orders", "lineitem", "nation"],
    19: ["part", "lineitem"],
}


def prelude(base, tables, fusion, preagg, pinned, workers):
    n = len(tables)
    scan = ";".join(f"scan:{i + 1}=gpu" for i in range(n))
    order = list(range(1, n + 1))
    parts = [f"SET pg_strom.device_map = '{scan}'"]
    if n > 1:
        joins = ";".join("join:" + ",".join(str(k) for k in order[:i + 1]) + "=gpu"
                         for i in range(1, n))
        parts.append(f"SET pg_strom.device_map = '{scan + ';' + joins}'")
        parts.append(f"SET pg_strom.join_order = '{','.join(str(k) for k in order)}'")
    return base + parts + [
        f"SET pg_strom.pinned_inner_buffer_threshold = '{pinned}'",
        "SET enable_mergejoin = 'off'", "SET enable_nestloop = 'off'",
        "SET pg_strom.enable_gpucache = 'on'",
        f"SET pg_strom.enable_fusion = '{'on' if fusion else 'off'}'",
        f"SET pg_strom.enable_gpupreagg = '{'on' if preagg else 'off'}'",
        f"SET max_parallel_workers_per_gather = {workers}",
    ]


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    cov = {c["query"]: c for c in json.loads(
        (ROOT / "results/stage9/coverage.json").read_text())["cases"]}
    out = {"cases": []}
    for q, tables in TABLES.items():
        c = cov[q]
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")
        n0, h0, _ = result_digest(env, "tpch", sql, base)
        rec = {"query": q, "fusion": c.get("fusion_flag"),
               "preagg": c.get("preagg"), "pinned": c.get("pinned_setting"),
               "workers": {}}
        for w in (0, 2, 4):
            stmts = prelude(base, tables, bool(c.get("fusion_flag")),
                            bool(c.get("preagg")), c.get("pinned_setting") or "0", w)
            vals = []
            try:
                for _ in range(3):
                    doc = json.loads(run_psql(env, "tpch", stmts +
                        [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=300).out)[0]
                    vals.append(doc["Execution Time"])
                n1, h1, _ = result_digest(env, "tpch", sql, stmts)
                rec["workers"][str(w)] = round(statistics.median(vals), 1)
                rec[f"equal_{w}"] = (n0 == n1 and h0 == h1)
            except Exception as exc:
                rec["workers"][str(w)] = None
                rec[f"error_{w}"] = str(exc)[:100]
        out["cases"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    (ROOT / "results/stage11/parallel.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
