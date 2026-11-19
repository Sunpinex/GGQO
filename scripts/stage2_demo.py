#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 2 演示：同一执行入口跑多种配置，输出统一运行记录。"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env, load_env_fixed  # noqa: E402
from ggqo.runner import run_case  # noqa: E402
from ggqo.splits import load_splits  # noqa: E402

QUERIES = {
    "demo_scan_agg": (
        "SELECT count(*) AS n, sum(l_extendedprice)::numeric(20,2) AS s "
        "FROM lineitem "
        "WHERE l_shipdate > DATE '1995-01-01' AND l_shipdate < DATE '1995-02-01'"
    ),
    "demo_hash_join": (
        "SELECT count(*) AS n, sum(l_extendedprice*(1-l_discount))::numeric(20,2) AS s "
        "FROM lineitem JOIN orders ON l_orderkey = o_orderkey "
        "WHERE o_orderdate < DATE '1995-03-15' AND l_shipdate > DATE '1995-03-15'"
    ),
    "demo_group_agg": (
        "SELECT l_returnflag, l_linestatus, count(*) AS n "
        "FROM lineitem WHERE l_shipdate <= DATE '1995-03-15' "
        "GROUP BY 1, 2 ORDER BY 1, 2"
    ),
}

MODES = ("native", "cpu", "par_off")


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    env_fixed = load_env_fixed(ROOT / "configs" / "env_fixed.json")
    splits = load_splits(ROOT / "configs" / "splits.json")
    out = ROOT / "results" / "stage2" / "records.jsonl"
    if out.exists():
        stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        out.rename(out.with_name(f"records.{stamp}.jsonl"))

    rows = []
    for query_id, sql in QUERIES.items():
        for mode in MODES:
            records = run_case(
                env=env, env_fixed=env_fixed, splits=splits,
                bench="tpch", query_id=query_id, sql=sql,
                mode=mode, out_path=str(out), reps=2,
            )
            for rec in records:
                summary = rec["actual"]["summary"] or {}
                rows.append({
                    "query": query_id,
                    "mode": mode,
                    "rep": rec["rep"],
                    "status": rec["status"],
                    "gpu_nodes": summary.get("gpu_nodes"),
                    "workers": summary.get("workers_launched"),
                    "exec_ms": rec["timing"]["execution_ms"],
                    "match": rec["constraints"]["match"],
                    "plan": (rec["actual"]["plan_sha256"] or "")[:12],
                    "result_n": (rec["result"] or {}).get("n"),
                })

    print(json.dumps(rows, ensure_ascii=False, indent=1))
    print("records:", out, "count:", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
