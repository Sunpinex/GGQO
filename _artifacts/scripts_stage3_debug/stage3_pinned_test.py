#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 3 第 4 步：Pinned 内表缓冲的实际效果验证（SF10）。"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo2.config import load_env  # noqa: E402
from ggqo2.db import run_psql  # noqa: E402
from ggqo2.plan import summarize  # noqa: E402

SQL = ("SELECT count(*) AS n FROM lineitem JOIN orders ON l_orderkey = o_orderkey "
       "WHERE o_orderdate < DATE '1995-03-15' AND l_shipdate > DATE '1995-03-15'")

BASE = ["SET statement_timeout = '300s'"]
OFF = BASE + ["SET pg_strom.pinned_inner_buffer_threshold = 0"]
ON = BASE + [
    "SET pg_strom.pinned_inner_buffer_threshold = 16",
    "SET pg_strom.pinned_inner_buffer_partition_size = '4096MB'",
    "SET pg_strom.cpu_fallback = off",
]


def run(env, prelude):
    stmt = f"EXPLAIN (ANALYZE, FORMAT JSON, VERBOSE) {SQL}"
    res = run_psql(env, "tpch10", prelude + [stmt], timeout_s=330)
    if res.rc != 0:
        return {"error": res.err.strip()[:300], "rc": res.rc}
    doc = json.loads(res.out)[0]
    summary = summarize(doc["Plan"])
    notices = [ln for ln in res.err.splitlines() if "pinned" in ln.lower()]
    return {
        "exec_ms": doc.get("Execution Time"),
        "wall_ms": round(res.elapsed_ms, 1),
        "plan": summary["plan_sha256"][:12],
        "gpu": summary["gpu_nodes"],
        "workers": summary["workers_launched"],
        "notices": notices,
    }


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    out = ROOT / "results" / "stage3" / "pinned_check.json"

    order = [("off", OFF), ("on", ON), ("on", ON), ("off", OFF), ("off", OFF), ("on", ON)]
    rows = []
    for idx, (name, prelude) in enumerate(order, 1):
        res = run(env, prelude)
        rows.append({"seq": idx, "case": name, **res})
        print(idx, name, res.get("exec_ms"), res.get("error", ""), res.get("notices"))

    def med(case):
        vals = [r["exec_ms"] for r in rows if r["case"] == case and "exec_ms" in r]
        return statistics.median(vals) if vals else None

    off_med, on_med = med("off"), med("on")
    ratio = round(on_med / off_med, 4) if off_med and on_med else None
    pinned_seen = any(r.get("notices") for r in rows if r["case"] == "on")

    payload = {
        "query": SQL,
        "db": "tpch10",
        "threshold_mb": 16,
        "partition_mb": 4096,
        "off_median_ms": off_med,
        "on_median_ms": on_med,
        "on_over_off": ratio,
        "pinned_notice_seen": pinned_seen,
        "rows": rows,
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("off_median", off_med, "on_median", on_med, "ratio", ratio,
          "pinned_notice", pinned_seen)
    print("written", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
