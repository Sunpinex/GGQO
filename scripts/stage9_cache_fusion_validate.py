#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：用新测量复核缓存/融合/并行度最优组合。"""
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
TABLES = {
    3: ["customer", "orders", "lineitem"],
    5: ["customer", "orders", "lineitem", "supplier", "nation", "region"],
    10: ["customer", "orders", "lineitem", "nation"],
}


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    prev = json.loads((ROOT / "results/stage9/cache_fusion.json").read_text())
    out = {"cases": []}
    for case in prev["cases"]:
        q = case["query"]
        tables = TABLES[q]
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")
        scan = ";".join(f"scan:{i + 1}=gpu" for i in range(len(tables)))
        joins = ";".join("join:" + ",".join(str(k + 1) for k in range(i + 1)) + "=gpu"
                         for i in range(1, len(tables)))
        dev = [f"SET pg_strom.device_map = '{scan + ';' + joins}'",
               f"SET pg_strom.join_order = '{','.join(str(i + 1) for i in range(len(tables)))}'",
               "SET pg_strom.pinned_inner_buffer_threshold = '0'",
               "SET enable_mergejoin = 'off'", "SET enable_nestloop = 'off'"]
        best = case["best"]
        best_prelude = base + dev + [
            f"SET pg_strom.enable_gpucache = '{best['cache']}'",
            f"SET pg_strom.enable_gpupreagg = '{best['fusion']}'",
            f"SET max_parallel_workers_per_gather = {best['workers']}"]

        def measure(prelude):
            vals = []
            for _ in range(3):
                doc = json.loads(run_psql(env, "tpch", prelude +
                    [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=240).out)[0]
                vals.append(doc["Execution Time"])
            return round(statistics.median(vals), 1)

        n0, h0, _ = result_digest(env, "tpch", sql, base)
        n1, h1, _ = result_digest(env, "tpch", sql, best_prelude)
        native = measure(base)
        chosen = measure(best_prelude)
        out["cases"].append({"query": q, "best": best,
                             "native_ms": native, "chosen_ms": chosen,
                             "delta_pct": round((chosen / native - 1) * 100, 2),
                             "result_equal": h0 == h1 and n0 == n1})
        print(json.dumps(out["cases"][-1], ensure_ascii=False), flush=True)
    p = ROOT / "results/stage9"
    (p / "cache_fusion_validate.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
