#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：enable_fusion 与 enable_gpupreagg 的组合影响。"""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
TABLES = {
    3: (["customer", "orders", "lineitem"],
        "scan:1=gpu;scan:2=gpu;scan:3=gpu;join:1,2=gpu;join:1,2,3=gpu"),
    10: (["customer", "orders", "lineitem", "nation"],
         "scan:1=gpu;scan:2=gpu;scan:3=gpu;scan:4=gpu;"
         "join:1,2=gpu;join:1,2,3=gpu;join:1,2,3,4=gpu"),
}


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    out = {"cases": []}
    for q, (tables, dev) in TABLES.items():
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")
        n0, h0, _ = result_digest(env, "tpch", sql, base)
        rec = {"query": q, "combos": []}
        for fusion, preagg in ((False, False), (False, True), (True, False), (True, True)):
            prelude = base + [
                f"SET pg_strom.device_map='{dev}'",
                f"SET pg_strom.join_order='{','.join(str(i + 1) for i in range(len(tables)))}'",
                "SET max_parallel_workers_per_gather=0",
                f"SET pg_strom.enable_fusion='{'on' if fusion else 'off'}'",
                f"SET pg_strom.enable_gpupreagg='{'on' if preagg else 'off'}'",
            ]
            vals, plan = [], None
            for _ in range(3):
                doc = json.loads(run_psql(env, "tpch", prelude +
                    [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=240).out)[0]
                vals.append(doc["Execution Time"])
                plan = doc["Plan"]
            n1, h1, _ = result_digest(env, "tpch", sql, prelude)
            rec["combos"].append({"fusion": fusion, "preagg": preagg,
                                  "ms": round(statistics.median(vals), 1),
                                  "equal": h0 == h1 and n0 == n1,
                                  "preagg_nodes": json.dumps(plan).count("GpuPreAgg")})
            print(rec["combos"][-1], flush=True)
        out["cases"].append(rec)
    (ROOT / "results/stage9/fusion_flag.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
