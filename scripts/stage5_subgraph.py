#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 5：小子图参照（穷举连接顺序）。"""
from __future__ import annotations

import itertools
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

TPCH = Path("/home/xsy/GGQO/tpchgen/queries")


def run(env, prelude, sql):
    res = run_psql(env, "tpch", prelude + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                   timeout_s=120)
    if res.rc != 0:
        return None
    return json.loads(res.out)[0].get("Execution Time")


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuned = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()]
    coverage = json.loads((ROOT / "results" / "stage5" / "coverage.json").read_text())

    out = {}
    for qid, num, n in (("tpch_q10", 10, 4), ("tpch_q16", 16, 4)):
        sql = (TPCH / f"tpch-{num:02d}.sql").read_text(encoding="utf-8")
        native = run(env, base, sql)
        results = {}
        for perm in itertools.permutations(range(1, n + 1)):
            key = ",".join(str(i) for i in perm)
            value = run(env, base + [f"SET pg_strom.join_order = '{key}'"], sql)
            if value:
                results[key] = round(value, 1)
        vals = list(results.values())
        probe = {k: results.get(k) for k in (
            ",".join(str(i) for i in range(1, n + 1)),
            ",".join(str(i) for i in range(n, 0, -1)),
            ",".join(str(i) for i in list(range(2, n + 1)) + [1]))}
        probe_vals = [v for v in probe.values() if v]
        out[qid] = {
            "n_orders": len(results),
            "native_ms": round(native, 1) if native else None,
            "best_ms": min(vals) if vals else None,
            "worst_ms": max(vals) if vals else None,
            "median_ms": round(statistics.median(vals), 1) if vals else None,
            "best_order": min(results, key=results.get) if results else None,
            "worst_order": max(results, key=results.get) if results else None,
            "gap_vs_native": round(1 - min(vals) / native, 4) if vals and native else None,
            "probe_best_ms": min(probe_vals) if probe_vals else None,
            "probe_gap_vs_exhaustive": round(1 - min(probe_vals) / min(vals), 4)
            if probe_vals and vals else None,
            "adaptive_ms": coverage.get(qid, {}).get("adaptive", {}).get("final_ms"),
        }
        print(qid, out[qid], flush=True)

    p = ROOT / "results" / "stage5" / "subgraph.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
