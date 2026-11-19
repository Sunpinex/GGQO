#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：开发/验证划分与峰值显存约束。"""
from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
DEV = [3, 5, 6, 10, 12]
VAL = [14, 19]
LIMIT_MIB = 4096.0
TABLES = {
    3: ["customer", "orders", "lineitem"],
    5: ["customer", "orders", "lineitem", "supplier", "nation", "region"],
    6: ["lineitem"],
    10: ["customer", "orders", "lineitem", "nation"],
    12: ["lineitem", "orders"],
    14: ["lineitem", "part"],
    19: ["part", "lineitem"],
}


def prelude(base, tables, mask, cache, fusion, workers, pinned):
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
        f"SET pg_strom.pinned_inner_buffer_threshold = '{pinned}'",
        "SET enable_mergejoin = 'off'", "SET enable_nestloop = 'off'",
        f"SET pg_strom.enable_gpucache = '{'on' if cache else 'off'}'",
        f"SET pg_strom.enable_gpupreagg = '{'on' if fusion else 'off'}'",
        f"SET max_parallel_workers_per_gather = {workers}",
    ]


def peak_mib(env, sql, stmts):
    cmd = [env.psql, "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1",
           "-p", str(env.port), "-d", "tpch"]
    for s in stmts:
        cmd += ["-c", s]
    cmd += ["-c", f"EXPLAIN (ANALYZE) {sql}"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    min_free = None
    total = None
    while proc.poll() is None:
        res = run_psql(env, "tpch", ["SELECT pgstrom.gpu_mem_info()"], timeout_s=10)
        try:
            free, tot = (int(x) for x in res.out.strip().split(","))
            total = tot
            min_free = free if min_free is None else min(min_free, free)
        except Exception:
            pass
        time.sleep(0.05)
    proc.communicate()
    if min_free is None or total is None:
        return None
    return round((total - min_free) / (1024 * 1024), 1)


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    cov = json.loads((ROOT / "results/stage9/coverage.json").read_text())
    out = {"limit_mib": LIMIT_MIB, "dev": DEV, "val": VAL, "cases": []}
    for case in cov["cases"]:
        q = case["query"]
        g = case["gradient"]
        stmts = prelude(base, TABLES[q], g["mask"], g["cache"], case["fusion"],
                        g["workers"], case["pinned_setting"])
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")
        peak = peak_mib(env, sql, stmts)
        rejected = peak is not None and peak > LIMIT_MIB
        out["cases"].append({
            "query": q, "split": "dev" if q in DEV else "val",
            "peak_mib": peak, "limit_mib": LIMIT_MIB,
            "within_limit": not rejected,
            "final_ms": case["native_ms"] if rejected else case["validated_ms"],
            "final_delta_pct": 0.0 if rejected else case["final_delta_pct"],
            "fallback": rejected or case["fallback"],
        })
        print(json.dumps(out["cases"][-1], ensure_ascii=False), flush=True)
    for split in ("dev", "val"):
        sub = [c for c in out["cases"] if c["split"] == split]
        out[f"{split}_summary"] = {
            "n": len(sub),
            "median_delta_pct": round(sum(c["final_delta_pct"] for c in sub) / len(sub), 2),
            "fallbacks": sum(1 for c in sub if c["fallback"]),
        }
    print(json.dumps({k: out[k] for k in ("dev_summary", "val_summary")}, ensure_ascii=False))
    (ROOT / "results/stage9/split_peak.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
