#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：构建侧交换的结果一致性。"""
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


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    sql = (QUERY_DIR / "tpch-03.sql").read_text().strip().rstrip(";")
    fixed = ["SET pg_strom.device_map='scan:1=gpu;scan:2=gpu;scan:3=gpu;"
             "join:1,2=gpu;join:1,2,3=gpu'",
             "SET pg_strom.join_order='1,2,3'",
             "SET pg_strom.enable_gpupreagg='off'",
             "SET max_parallel_workers_per_gather=0"]
    n0, h0, _ = result_digest(env, "tpch", sql, base + fixed)
    out = {"baseline": {"n": n0, "digest": h0}, "cases": []}
    for label, build in (("default", ""), ("build_lineitem", "1,2,3=3"),
                         ("build_orders_customer", "1,2=2;1,2,3=3")):
        prelude = base + fixed + [f"SET pg_strom.join_build='{build}'"]
        n, h, _ = result_digest(env, "tpch", sql, prelude)
        vals = []
        for _ in range(3):
            doc = json.loads(run_psql(env, "tpch", prelude +
                [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=240).out)[0]
            vals.append(doc["Execution Time"])
        out["cases"].append({"label": label, "build": build,
                             "equal": n == n0 and h == h0,
                             "ms": round(statistics.median(vals), 1)})
        print(out["cases"][-1], flush=True)
    (ROOT / "results/stage9/direction.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
