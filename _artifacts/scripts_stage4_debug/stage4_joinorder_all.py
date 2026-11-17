#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A+ 结构档：执行全部三种顺序，取实测最快计算间隙。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo2.config import load_env  # noqa: E402
from ggqo2.db import run_psql  # noqa: E402
from ggqo2.plan import summarize  # noqa: E402

TPCH = Path("/home/xsy/GGQO/tpchgen/queries")
TPCDS = Path("/home/xsy/GGQO/tpcds-data/queries_pg")


def run(env, db, prelude, sql):
    stmt = f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"
    res = run_psql(env, db, prelude + [stmt], timeout_s=120)
    if res.rc != 0:
        return {"error": res.err.strip()[:120]}
    doc = json.loads(res.out)[0]
    s = summarize(doc["Plan"])
    return {"ms": doc.get("Execution Time"), "plan": s["plan_sha256"][:12],
            "gpu": s["gpu_nodes"]}


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuned = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = ["SET statement_timeout = '60s'"] + [
        f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()
    ]
    targets = [
        ("tpch_q5", TPCH / "tpch-05.sql", "tpch", 6),
        ("tpch_q8", TPCH / "tpch-08.sql", "tpch", 7),
        ("tpch_q9", TPCH / "tpch-09.sql", "tpch", 6),
        ("tpcds_q29", TPCDS / "tpcds-29.sql", "tpcds", 8),
    ]
    out = {}
    for qid, path, db, n in targets:
        sql = path.read_text(encoding="utf-8")
        orders = {
            "forward": list(range(1, n + 1)),
            "reversed": list(range(n, 0, -1)),
            "rotated": list(range(2, n + 1)) + [1],
        }
        res = {}
        for name, order in orders.items():
            prelude = base + ["SET pg_strom.join_order = '" + ",".join(map(str, order)) + "'"]
            res[name] = run(env, db, prelude, sql)
            print(qid, name, res[name], flush=True)
        native = run(env, db, base, sql)
        vals = [v["ms"] for v in res.values() if "ms" in v]
        entry = {"orders": res, "native": native,
                 "amplification": round(max(vals) / min(vals), 3) if len(vals) >= 2 else None,
                 "gap": round(1 - min(vals) / native["ms"], 4)
                 if vals and native.get("ms") else None}
        out[qid] = entry
        print(qid, "native", native, "gap", entry["gap"], "amp", entry["amplification"], flush=True)

    p = ROOT / "results" / "stage4" / "joinorder_all.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
