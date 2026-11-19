#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：显存峰值与首次/后续执行耗时。"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
TABLES = {
    3: ["customer", "orders", "lineitem"],
    5: ["customer", "orders", "lineitem", "supplier", "nation", "region"],
    10: ["customer", "orders", "lineitem", "nation"],
}


def prelude(base, tables, mask, cache, fusion, workers):
    scan = ";".join(f"scan:{i + 1}={'gpu' if mask[i] else 'cpu'}"
                    for i in range(len(tables)))
    joins = ";".join("join:" + ",".join(str(k + 1) for k in range(i + 1)) +
                     f"={'gpu' if all(mask[:i + 1]) else 'cpu'}"
                     for i in range(1, len(tables)))
    return base + [
        f"SET pg_strom.device_map = '{scan + ';' + joins}'",
        f"SET pg_strom.join_order = '{','.join(str(i + 1) for i in range(len(tables)))}'",
        "SET pg_strom.pinned_inner_buffer_threshold = '0'",
        "SET enable_mergejoin = 'off'", "SET enable_nestloop = 'off'",
        f"SET pg_strom.enable_gpucache = '{'on' if cache else 'off'}'",
        f"SET pg_strom.enable_gpupreagg = '{'on' if fusion else 'off'}'",
        f"SET max_parallel_workers_per_gather = {workers}",
    ]


def sample_run(env, sql, stmts):
    cmd = [env.psql, "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1",
           "-p", str(env.port), "-d", "tpch"]
    for s in stmts:
        cmd += ["-c", s]
    cmd += ["-c", f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    min_free = None
    while proc.poll() is None:
        res = run_psql(env, "tpch", ["SELECT pgstrom.gpu_mem_info()"], timeout_s=10)
        try:
            free, total = (int(x) for x in res.out.strip().split(","))
            min_free = free if min_free is None else min(min_free, free)
            if total:
                last_total = total
        except Exception:
            last_total = None
        time.sleep(0.05)
    out, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(err.strip()[:160])
    doc = json.loads(out)[0]
    used = None
    if min_free is not None and last_total:
        used = round((last_total - min_free) / (1024 * 1024), 1)
    return round(doc["Execution Time"], 1), used


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    system = json.loads((ROOT / "results/stage9/system_runs.json").read_text())
    out = {"cases": []}
    for case in system["cases"]:
        q = case["query"]
        tables = TABLES[q]
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")
        sel = case["selected"]
        chosen = prelude(base, tables, sel["mask"], sel["cache"], sel["fusion"], sel["workers"])
        rows = {"query": q,
                "selected": {"cache": sel["cache"], "fusion": sel["fusion"],
                             "workers": sel["workers"]}}
        for mode, prelude_stmts in (("native", base), ("chosen", chosen)):
            times, mems = [], []
            for _ in range(3):
                ms, used = sample_run(env, sql, prelude_stmts)
                times.append(ms)
                if used is not None:
                    mems.append(used)
            rows[mode] = {"first_ms": times[0],
                          "warm_ms": round(statistics.median(times[1:]), 1),
                          "peak_used_mib": round(max(mems), 1) if mems else None}
        out["cases"].append(rows)
        print(json.dumps(rows, ensure_ascii=False), flush=True)
    (ROOT / "results/stage9/memory.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
