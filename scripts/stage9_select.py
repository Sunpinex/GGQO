#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：选择集挑选组合，复核集验证，劣于原生则回退。"""
from __future__ import annotations

import itertools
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


def qfile(q):
    for name in (f"tpch-{q}.sql", f"tpch-{q:02d}.sql"):
        if (QUERY_DIR / name).exists():
            return QUERY_DIR / name
    raise FileNotFoundError(q)


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    out = {"cases": []}
    for q, tables in TABLES.items():
        sql = qfile(q).read_text().strip().rstrip(";")
        scan = ";".join(f"scan:{i + 1}=gpu" for i in range(len(tables)))
        joins = ";".join("join:" + ",".join(str(k + 1) for k in range(i + 1)) + "=gpu"
                         for i in range(1, len(tables)))
        dev = [f"SET pg_strom.device_map = '{scan + ';' + joins}'",
               f"SET pg_strom.join_order = '{','.join(str(i + 1) for i in range(len(tables)))}'",
               "SET pg_strom.pinned_inner_buffer_threshold = '0'",
               "SET enable_mergejoin = 'off'", "SET enable_nestloop = 'off'"]

        def measure(prelude, reps):
            vals = []
            for _ in range(reps):
                doc = json.loads(run_psql(env, "tpch", prelude +
                    [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=300).out)[0]
                vals.append(doc["Execution Time"])
            return statistics.median(vals)

        n0, h0, _ = result_digest(env, "tpch", sql, base)
        native = round(measure(base, 3), 1)

        combos = []
        for cache, fusion, workers in itertools.product(("on", "off"), ("on", "off"), (0, 2)):
            prelude = base + dev + [
                f"SET pg_strom.enable_gpucache = '{cache}'",
                f"SET pg_strom.enable_gpupreagg = '{fusion}'",
                f"SET max_parallel_workers_per_gather = {workers}"]
            ms = round(measure(prelude, 1), 1)
            combos.append({"cache": cache, "fusion": fusion, "workers": workers,
                           "select_ms": ms})
        best = min(combos, key=lambda c: c["select_ms"])
        best_prelude = base + dev + [
            f"SET pg_strom.enable_gpucache = '{best['cache']}'",
            f"SET pg_strom.enable_gpupreagg = '{best['fusion']}'",
            f"SET max_parallel_workers_per_gather = {best['workers']}"]
        validated = round(measure(best_prelude, 3), 1)
        n1, h1, _ = result_digest(env, "tpch", sql, best_prelude)

        fallback = validated > native
        out["cases"].append({
            "query": q, "native_ms": native,
            "selected": best, "select_ms": best["select_ms"],
            "validated_ms": validated,
            "selected_delta_pct": round((validated / native - 1) * 100, 2),
            "fallback": fallback,
            "final": "native" if fallback else "selected",
            "final_ms": native if fallback else validated,
            "final_delta_pct": 0.0 if fallback else round((validated / native - 1) * 100, 2),
            "result_equal": h0 == h1 and n0 == n1,
            "combos": combos,
        })
        print(json.dumps(out["cases"][-1], ensure_ascii=False), flush=True)
    p = ROOT / "results/stage9"
    (p / "selection.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                      encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
