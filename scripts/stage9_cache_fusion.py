#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：固定设备与顺序，测量缓存、融合与并行度的影响。"""
from __future__ import annotations

import hashlib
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
        order = ",".join(str(i + 1) for i in range(len(tables)))
        joins = ";".join("join:" + ",".join(str(k + 1) for k in range(i + 1)) + "=gpu"
                         for i in range(1, len(tables)))
        dev = [f"SET pg_strom.device_map = '{scan + ';' + joins}'",
               f"SET pg_strom.join_order = '{order}'",
               "SET pg_strom.pinned_inner_buffer_threshold = '0'",
               "SET enable_mergejoin = 'off'", "SET enable_nestloop = 'off'"]

        n0, h0, _ = result_digest(env, "tpch", sql, base)
        native_times = []
        for _ in range(2):
            doc = json.loads(run_psql(env, "tpch", base +
                [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=240).out)[0]
            native_times.append(doc["Execution Time"])

        rows = []
        for cache, fusion, workers in itertools.product(("on", "off"), ("on", "off"), (0, 2)):
            prelude = base + dev + [
                f"SET pg_strom.enable_gpucache = '{cache}'",
                f"SET pg_strom.enable_gpupreagg = '{fusion}'",
                f"SET max_parallel_workers_per_gather = {workers}"]
            times, plan_hash, gpu = [], None, 0
            for _ in range(2):
                doc = json.loads(run_psql(env, "tpch", prelude +
                    [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=240).out)[0]
                times.append(doc["Execution Time"])
                plan_hash = hashlib.sha256(json.dumps(doc["Plan"], sort_keys=True)
                                           .encode()).hexdigest()[:10]
                gpu = json.dumps(doc["Plan"]).count("Gpu")
            n1, h1, _ = result_digest(env, "tpch", sql, prelude)
            rows.append({"cache": cache, "fusion": fusion, "workers": workers,
                         "ms": round(statistics.median(times), 1),
                         "plan": plan_hash, "gpu_mentions": gpu,
                         "result_equal": h0 == h1 and n0 == n1})
        best = min(rows, key=lambda r: r["ms"])
        out["cases"].append({"query": q,
                             "native_ms": round(statistics.median(native_times), 1),
                             "best": best,
                             "best_delta_pct": round((best["ms"] / statistics.median(native_times) - 1) * 100, 2),
                             "combos": rows})
        print(json.dumps(out["cases"][-1], ensure_ascii=False), flush=True)
    p = ROOT / "results/stage9"
    p.mkdir(parents=True, exist_ok=True)
    (p / "cache_fusion.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                         encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
