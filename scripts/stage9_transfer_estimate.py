#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：传输量估计（行数 × 宽度），与工作集分开。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
TABLES = {
    3: ["customer", "orders", "lineitem"],
    5: ["customer", "orders", "lineitem", "supplier", "nation", "region"],
    6: ["lineitem"],
    10: ["customer", "orders", "lineitem", "nation"],
    12: ["lineitem", "orders"],
    14: ["lineitem", "part"],
    19: ["part", "lineitem"],
}


def prelude(base, tables, mask, cache, fusion, workers):
    scan = ";".join(f"scan:{i + 1}={'gpu' if mask[i] else 'cpu'}"
                    for i in range(len(tables)))
    parts = [f"SET pg_strom.device_map = '{scan}'"]
    if len(tables) > 1:
        joins = ";".join("join:" + ",".join(str(k + 1) for k in range(i + 1)) +
                         f"={'gpu' if all(mask[:i + 1]) else 'cpu'}"
                         for i in range(1, len(tables)))
        parts.append(f"SET pg_strom.device_map = '{scan + ';' + joins}'")
        parts.append(f"SET pg_strom.join_order = "
                     f"'{','.join(str(i + 1) for i in range(len(tables)))}'")
    return base + parts + [
        "SET pg_strom.pinned_inner_buffer_threshold = '0'",
        "SET enable_mergejoin = 'off'", "SET enable_nestloop = 'off'",
        f"SET pg_strom.enable_gpucache = '{'on' if cache else 'off'}'",
        f"SET pg_strom.enable_gpupreagg = '{'on' if fusion else 'off'}'",
        f"SET max_parallel_workers_per_gather = {workers}",
    ]


def estimate(node, acc):
    provider = str(node.get("Custom Plan Provider", ""))
    if provider.startswith("Gpu"):
        rows = float(node.get("Actual Rows", 0) or 0) * float(node.get("Actual Loops", 1) or 1)
        width = float(node.get("Plan Width", 0) or 0)
        acc.append(rows * width)
    for child in node.get("Plans", []):
        estimate(child, acc)
    return acc


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    coverage = json.loads((ROOT / "results/stage9/coverage.json").read_text())
    out = {"cases": []}
    for case in coverage["cases"]:
        q = case["query"]
        grad = case["gradient"]
        stmts = prelude(base, TABLES[q], grad["mask"], grad["cache"],
                        case["fusion"], grad["workers"])
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")
        doc = json.loads(run_psql(env, "tpch", stmts +
            [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=240).out)[0]
        vals = estimate(doc["Plan"], [])
        out["cases"].append({"query": q,
                             "estimated_bytes": int(sum(vals)),
                             "estimated_mib": round(sum(vals) / (1024 * 1024), 2),
                             "gpu_nodes": len(vals)})
        print(json.dumps(out["cases"][-1], ensure_ascii=False), flush=True)
    (ROOT / "results/stage9/transfer_estimate.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
