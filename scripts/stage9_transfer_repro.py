#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：复现阶段 6 的传输标定用例。"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402
from ggqo.labels import plan_transfer_bytes  # noqa: E402

CASES = {
    "lineitem_supplier": "SELECT count(*) FROM lineitem l JOIN supplier s ON l.l_suppkey = s.s_suppkey",
    "lineitem_part": "SELECT count(*) FROM lineitem l JOIN part p ON l.l_partkey = p.p_partkey",
    "lineitem_partssupp": "SELECT count(*) FROM lineitem l JOIN partsupp ps ON l.l_partkey = ps.ps_partkey AND l.l_suppkey = ps.ps_suppkey",
    "lineitem_orders": "SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey = o.o_orderkey",
}


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    old = json.loads((ROOT / "results/stage6/transfer.json").read_text())
    prelude = ["SET pg_strom.device_map = 'scan:1=gpu;scan:2=gpu;join:1,2=gpu'",
               "SET max_parallel_workers_per_gather = 0",
               "SET pg_strom.explain_developer_mode = on",
               "SET pg_strom.join_order = '1,2'"]
    out = {"cases": {}}
    for name, sql in CASES.items():
        vals, sizes = [], []
        for _ in range(3):
            res = run_psql(env, "tpch", prelude +
                           [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=180)
            if res.rc != 0:
                raise RuntimeError(f"{name}: {res.err.strip()[:200]}")
            doc = json.loads(res.out)[0]
            vals.append(doc.get("Execution Time"))
            sizes.append(plan_transfer_bytes(doc["Plan"]))
        new = {"ms": round(statistics.median(vals), 1),
               "bytes": int(statistics.median(sizes))}
        ref = old["cases"].get(name, {}).get("gpu", {})
        out["cases"][name] = {"now": new,
                              "stage6": {"ms": ref.get("ms"), "bytes": ref.get("bytes")},
                              "bytes_ratio": round(new["bytes"] / ref["bytes"], 3)
                              if ref.get("bytes") else None}
        print(json.dumps(out["cases"][name], ensure_ascii=False), flush=True)
    (ROOT / "results/stage9/transfer_repro.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
