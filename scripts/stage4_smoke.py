#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 4：先导查询冒烟（stock 配置各跑一次）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402
from ggqo.plan import summarize  # noqa: E402

TPCDS_DIR = Path("/home/xsy/GGQO/tpcds-data/queries_pg")

QUERIES = [
    {"id": "ds_q77", "bench": "tpcds", "db": "tpcds", "file": TPCDS_DIR / "tpcds-77.sql"},
    {"id": "ds_q72", "bench": "tpcds", "db": "tpcds", "file": TPCDS_DIR / "tpcds-72.sql"},
    {"id": "ds_q29", "bench": "tpcds", "db": "tpcds", "file": TPCDS_DIR / "tpcds-29.sql"},
    {"id": "T01", "bench": "tpch", "db": "tpch", "sql":
        "WITH wide AS MATERIALIZED ("
        "SELECT l.l_orderkey, l.l_extendedprice, l.l_discount, o.o_comment "
        "FROM lineitem l JOIN orders o ON l.l_orderkey = o.o_orderkey "
        "WHERE o.o_orderdate >= DATE '1996-01-01' AND o.o_orderdate < DATE '1996-02-01') "
        "SELECT count(*) AS n, sum(length(wide.o_comment)) AS s FROM wide"},
    {"id": "T02", "bench": "tpch", "db": "tpch", "sql":
        "WITH wide AS MATERIALIZED ("
        "SELECT l.l_orderkey, l.l_extendedprice, l.l_discount, o.o_comment "
        "FROM lineitem l JOIN orders o ON l.l_orderkey = o.o_orderkey "
        "WHERE o.o_orderdate >= DATE '1996-01-01' AND o.o_orderdate < DATE '1996-04-01') "
        "SELECT count(*) AS n, sum(length(wide.o_comment)) AS s FROM wide"},
    {"id": "T03", "bench": "tpch", "db": "tpch", "sql":
        "WITH wide AS MATERIALIZED ("
        "SELECT l.l_orderkey, l.l_extendedprice, l.l_discount, o.o_comment "
        "FROM lineitem l JOIN orders o ON l.l_orderkey = o.o_orderkey "
        "WHERE o.o_orderdate >= DATE '1996-01-01' AND o.o_orderdate < DATE '1996-07-01') "
        "SELECT count(*) AS n, sum(length(wide.o_comment)) AS s FROM wide"},
    {"id": "M01", "bench": "tpch10", "db": "tpch10", "sql":
        "SELECT count(*) AS n FROM orders o JOIN lineitem l ON o.o_orderkey = l.l_orderkey "
        "WHERE o.o_orderdate >= DATE '1998-12-01' AND o.o_orderdate < DATE '1999-01-01'"},
    {"id": "M02", "bench": "tpch10", "db": "tpch10", "sql":
        "SELECT count(*) AS n FROM orders o JOIN lineitem l ON o.o_orderkey = l.l_orderkey "
        "WHERE o.o_orderdate >= DATE '1998-12-01' AND o.o_orderdate < DATE '1998-12-08'"},
]


def load_sql(q: dict) -> str:
    if "sql" in q:
        return q["sql"]
    return q["file"].read_text(encoding="utf-8").strip().rstrip(";").strip()


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    rows = []
    for q in QUERIES:
        sql = load_sql(q)
        stmt = f"EXPLAIN (ANALYZE, FORMAT JSON, VERBOSE) {sql}"
        res = run_psql(env, q["db"], ["SET statement_timeout = '300s'", stmt], timeout_s=330)
        if res.rc != 0:
            row = {"id": q["id"], "status": "error", "error": res.err.strip()[:200]}
        else:
            doc = json.loads(res.out)[0]
            s = summarize(doc["Plan"])
            row = {"id": q["id"], "status": "ok", "exec_ms": doc.get("Execution Time"),
                   "gpu": s["gpu_nodes"], "workers": s["workers_launched"],
                   "plan": s["plan_sha256"][:12]}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
    ok = sum(1 for r in rows if r["status"] == "ok")
    print(f"smoke ok={ok}/{len(rows)}")
    out = ROOT / "results" / "stage4" / "smoke.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
