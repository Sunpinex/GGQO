#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：CPU 连接算法扩展实验。"""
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
CASES = {
    10: (["customer", "orders", "lineitem", "nation"],
         "scan:1=gpu;scan:2=gpu;scan:3=gpu;scan:4=cpu;"
         "join:1,2=gpu;join:1,2,3=gpu;join:1,2,3,4=cpu"),
    14: (["lineitem", "part"],
         "scan:1=gpu;scan:2=cpu;join:1,2=cpu"),
}


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    out = {"cases": []}
    for q, (tables, dev) in CASES.items():
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")
        n0, h0, _ = result_digest(env, "tpch", sql, base)
        rec = {"query": q, "algos": []}
        for algo, gucs in (
            ("hash", ["SET enable_hashjoin='on'", "SET enable_mergejoin='off'",
                      "SET enable_nestloop='off'"]),
            ("merge", ["SET enable_hashjoin='off'", "SET enable_mergejoin='on'",
                       "SET enable_nestloop='off'"]),
            ("nestloop", ["SET enable_hashjoin='off'", "SET enable_mergejoin='off'",
                          "SET enable_nestloop='on'"]),
        ):
            prelude = base + [f"SET pg_strom.device_map='{dev}'",
                              f"SET pg_strom.join_order="
                              f"'{','.join(str(i + 1) for i in range(len(tables)))}'",
                              "SET max_parallel_workers_per_gather=0"] + gucs
            try:
                vals, plan = [], None
                for _ in range(3):
                    doc = json.loads(run_psql(env, "tpch", prelude +
                        [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=240).out)[0]
                    vals.append(doc["Execution Time"])
                    plan = doc["Plan"]
                n1, h1, _ = result_digest(env, "tpch", sql, prelude)
                types = []
                def walk(n):
                    t = str(n.get("Node Type"))
                    if "Join" in t or t == "Nested Loop":
                        types.append(t)
                    for c in n.get("Plans", []):
                        walk(c)
                walk(plan)
                rec["algos"].append({"algo": algo, "ms": round(statistics.median(vals), 1),
                                     "join_types": sorted(set(types)),
                                     "equal": h0 == h1 and n0 == n1})
            except Exception as exc:
                rec["algos"].append({"algo": algo, "error": str(exc)[:140]})
            print(rec["algos"][-1], flush=True)
        out["cases"].append(rec)
    (ROOT / "results/stage9/cpu_algos.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
