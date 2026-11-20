#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：显存采样与 Pinned 日志验证。"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

QUERIES = [
    ("group_2400", "SELECT o_orderdate, count(*) FROM orders GROUP BY 1 ORDER BY 2 DESC LIMIT 10"),
    ("group_150k", "SELECT o_custkey, count(*) FROM orders GROUP BY 1 ORDER BY 2 DESC LIMIT 10"),
    ("group_1_5m", "SELECT l_orderkey, count(*) FROM lineitem GROUP BY 1 ORDER BY 2 DESC LIMIT 10"),
]


def mem_info(env):
    out = subprocess.run(
        [env.psql, "-X", "-q", "-A", "-t", "-p", str(env.port), "-d", "tpch",
         "-c", "SELECT pgstrom.gpu_mem_info()"],
        capture_output=True, text=True)
    if out.returncode != 0:
        return None
    free_b, total_b = out.stdout.strip().split(",")
    return int(free_b), int(total_b)


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    run_psql(env, "tpch", ["CREATE OR REPLACE FUNCTION pgstrom.gpu_mem_info() "
                           "RETURNS text AS 'pg_strom','pgstrom_gpu_mem_info' "
                           "LANGUAGE C STRICT"])
    base = mem_info(env)
    print("base", base, flush=True)

    tuned = json.loads((ROOT / "results/exp1_structure_gap/tuning_summary.json").read_text())
    prelude = ["SET statement_timeout = '120s'", "SET max_parallel_workers_per_gather = 0"] + [
        f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()]

    out = {"base": base, "queries": {}}
    for name, sql in QUERIES:
        cmd = [env.psql, "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1",
               "-p", str(env.port), "-d", "tpch"]
        for stmt in prelude + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"]:
            cmd += ["-c", stmt]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        min_free = base[0]
        while proc.poll() is None:
            cur = mem_info(env)
            if cur:
                min_free = min(min_free, cur[0])
            time.sleep(0.05)
        stdout, stderr = proc.communicate()
        if proc.returncode != 0:
            out["queries"][name] = {"error": stderr.strip()[:120]}
            continue
        doc = json.loads(stdout)[0]
        peak_mib = round((base[0] - min_free) / (1024 * 1024), 2)
        out["queries"][name] = {"ms": doc.get("Execution Time"), "peak_mib": peak_mib}
        print(name, out["queries"][name], flush=True)

    pinned = {}
    for th in ("1MB", "64MB"):
        res = run_psql(env, "tpch", [
            f"SET pg_strom.pinned_inner_buffer_threshold = '{th}'",
            "EXPLAIN (ANALYZE, VERBOSE) SELECT count(*) FROM lineitem l "
            "JOIN part p ON l.l_partkey = p.p_partkey"])
        pinned[th] = {"rc": res.rc, "log": [l for l in res.err.splitlines()
                                            if "GGQO_PINNED" in l][:3]}
    out["pinned"] = pinned

    p = ROOT / "results" / "exp2_cost_model" / "peak_sampled.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
