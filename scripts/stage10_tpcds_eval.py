#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 10 补充：TPC-DS 开发子图抽样（三条查询）。

query12 用 PostgreSQL 版本，query13、query15 直接用库内文件；
每条做原生与全 GPU（融合开）对照，记录中位耗时与结果。
结果：results/stage10/tpcds_eval.json
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path("/home/xsy/GGQO/repo")
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402

SRC = Path(__file__).resolve().parent.parent / "data" / "tpcds_queries"
QUERIES = [("query12", "query12_pg.sql"), ("query13", "query13.sql"),
           ("query15", "query15.sql")]
DEVICE_MAP = "SET pg_strom.device_map = 'scan:1=gpu;scan:2=gpu;scan:3=gpu;" \
             "scan:4=gpu;scan:5=gpu;scan:6=gpu;scan:7=gpu'"
ARMS = {
    "native": [],
    "gpu_fusion_on": [DEVICE_MAP, "SET pg_strom.enable_fusion = 'on'",
                      "SET pg_strom.enable_gpupreagg = 'on'",
                      "SET max_parallel_workers_per_gather = 0"],
}
REPS = 3


def run_arm(env, sql, prelude):
    stmts = ["SET statement_timeout='180s'"] + prelude
    times, errs = [], []
    for _ in range(REPS):
        res = run_psql(env, "tpcds", stmts +
                       [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=240)
        if res.rc != 0:
            errs.append(res.err.strip().splitlines()[0][:100])
            continue
        doc = json.loads(res.out)[0]
        times.append(round(doc["Execution Time"], 1))
    return {"ms": round(statistics.median(times), 1) if times else None,
            "runs": times, "errors": errs[:2]}


def main() -> int:
    env = load_env(ROOT / "configs/server.yaml")
    out = {"queries": [], "reps": REPS}
    for name, filename in QUERIES:
        path = SRC / filename
        if not path.exists():
            out["queries"].append({"query": name, "status": "missing"})
            continue
        sql = path.read_text().strip().rstrip(";")
        rec = {"query": name, "file": filename}
        for arm, prelude in ARMS.items():
            rec[arm] = run_arm(env, sql, prelude)
        native = rec["native"]["ms"]
        gpu = rec["gpu_fusion_on"]["ms"]
        if native and gpu:
            rec["delta_pct"] = round((gpu / native - 1) * 100, 2)
            n0, h0, _ = result_digest(env, "tpcds", sql, ["SET statement_timeout='180s'"])
            n1, h1, _ = result_digest(env, "tpcds", sql,
                                      ["SET statement_timeout='180s'"] + ARMS["gpu_fusion_on"])
            rec["result_equal"] = (n0 == n1 and h0 == h1)
        out["queries"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    (ROOT / "results/exp5_direction/tpcds_eval.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
