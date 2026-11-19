#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：Pinned 复测探针。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")


def keys_with(node, needle, out):
    for k, v in node.items():
        if needle.lower() in k.lower():
            out.append((k, str(v)[:100]))
        if isinstance(v, dict):
            keys_with(v, needle, out)
        elif isinstance(v, list):
            for x in v:
                if isinstance(x, dict):
                    keys_with(x, needle, out)
    return out


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    sql = (QUERY_DIR / "tpch-03.sql").read_text().strip().rstrip(";")
    dev = ["SET pg_strom.device_map = 'scan:1=gpu;scan:2=gpu;scan:3=gpu;join:1,2=gpu;join:1,2,3=gpu'",
           "SET pg_strom.join_order = '1,2,3'",
           "SET max_parallel_workers_per_gather = 2",
           "SET pg_strom.enable_gpucache = 'off'"]
    n0, h0, _ = result_digest(env, "tpch", sql, base + dev)
    print("baseline", n0, h0)
    for th in ("0", "1MB", "16MB", "64MB", "256MB"):
        prelude = base + dev + [f"SET pg_strom.pinned_inner_buffer_threshold = '{th}'"]
        n, h, _ = result_digest(env, "tpch", sql, prelude)
        res = run_psql(env, "tpch", prelude + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                       timeout_s=240)
        if res.rc != 0:
            print(th, "ERROR", res.err[:120])
            continue
        doc = json.loads(res.out)[0]
        vals = keys_with(doc["Plan"], "pinned", [])
        vals += keys_with(doc["Plan"], "rescan", [])
        print(th, "rows", n, "digest_ok", h == h0, "ms", round(doc["Execution Time"], 1))
        for k, v in vals[:6]:
            print("   ", k, "=", v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
