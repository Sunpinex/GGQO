#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 8：采集连接基数样本，供基础估计器训练。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
QUERIES = [3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 16, 19, 22]


def joins(node, out=None):
    out = [] if out is None else out
    nt = str(node.get("Node Type"))
    if "Join" in nt or nt == "Nested Loop":
        out.append(node)
    for c in node.get("Plans", []):
        joins(c, out)
    return out


def card(node):
    return float(node.get("Actual Rows", 0) or 0) * float(node.get("Actual Loops", 1) or 1)


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/exp1_structure_gap/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    prelude = base + ["SET pg_strom.enabled = 'off'",
                      "SET max_parallel_workers_per_gather = 0"]
    rows = []
    for q in QUERIES:
        f = QUERY_DIR / f"tpch-{q}.sql"
        if not f.exists():
            f = QUERY_DIR / f"tpch-{q:02d}.sql"
        if not f.exists():
            continue
        sql = f.read_text().strip().rstrip(";")
        res = run_psql(env, "tpch", prelude + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                       timeout_s=240)
        if res.rc != 0:
            print("skip", q, res.err[:80])
            continue
        plan = json.loads(res.out)[0]["Plan"]
        for jn in joins(plan):
            kids = jn.get("Plans", [])
            if len(kids) != 2:
                continue
            nt = str(jn.get("Node Type"))
            rows.append({
                "query": q,
                "join_type": nt,
                "left_card": card(kids[0]),
                "right_card": card(kids[1]),
                "out_card": card(jn),
                "equality": 1 if ("Hash Cond" in jn or "Merge Cond" in jn) else 0,
                "left_width": kids[0].get("Plan Width", 0),
                "right_width": kids[1].get("Plan Width", 0),
            })
        print("done", q, flush=True)
    p = ROOT / "results/stage8"
    p.mkdir(parents=True, exist_ok=True)
    with (p / "cardinality.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("records", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
