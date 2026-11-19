#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 5：覆盖清单与带预算守卫的自适应基线。"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

TPCH = Path("/home/xsy/GGQO/tpchgen/queries")
QUERIES = [("tpch_q5", 5, 6), ("tpch_q7", 7, 5), ("tpch_q8", 8, 7),
           ("tpch_q9", 9, 6), ("tpch_q10", 10, 4), ("tpch_q16", 16, 4)]


def one(env, base, prelude, sql, timeout_ms):
    stmts = [f"SET statement_timeout = '{timeout_ms}ms'"] + base + prelude + \
            [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"]
    res = run_psql(env, "tpch", stmts, timeout_s=timeout_ms / 1000 + 15)
    if res.rc != 0:
        return None
    return json.loads(res.out)[0].get("Execution Time")


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuned = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()]
    labels = [json.loads(l) for l in
              (ROOT / "results" / "stage5" / "labels_v2.jsonl").read_text().splitlines()
              if l.strip()]

    out = {}
    for qid, num, n in QUERIES:
        sql = (TPCH / f"tpch-{num:02d}.sql").read_text(encoding="utf-8")
        fwd = ",".join(str(i) for i in range(1, n + 1))
        rot = ",".join(str(i) for i in list(range(2, n + 1)) + [1])
        rows = [r for r in labels if r["query"] == qid and r["status"] == "ok"]
        med = {}
        for cfg in ("native", "cpu", "gpu", "par_off", "fusion_off",
                    "order_fwd", "order_rev", "order_rot"):
            vals = [r["exec_ms"] for r in rows if r["config"] == cfg]
            if vals:
                med[cfg] = round(statistics.median(vals), 1)
        native = med.get("native")

        native_ms = one(env, base, [], sql, 120000)
        budget = max(int(native_ms * 2), 500) if native_ms else 1000
        probes = [
            ("order_fwd", [f"SET pg_strom.join_order = '{fwd}'"]),
            ("order_rot", [f"SET pg_strom.join_order = '{rot}'"]),
            ("par_off", ["SET max_parallel_workers_per_gather = 0"]),
        ]
        probe_ms = {}
        for name, prelude in probes:
            value = one(env, base, prelude, sql, budget)
            probe_ms[name] = value if value is not None else "aborted"
        valid = {k: v for k, v in probe_ms.items() if isinstance(v, (int, float))}
        best = min(valid, key=lambda k: valid[k]) if valid else "native"
        final = native_ms if best == "native" else one(
            env, base, dict(probes)[best], sql, 120000)

        out[qid] = {
            "medians": med,
            "structure_gap": round(1 - min(med["order_fwd"], med["order_rev"], med["order_rot"]) / native, 4)
            if native and all(k in med for k in ("order_fwd", "order_rev", "order_rot")) else None,
            "device_gap": round(1 - min(med["cpu"], med["gpu"]) / native, 4)
            if native and "cpu" in med and "gpu" in med else None,
            "fusion_gap": round(1 - med["fusion_off"] / native, 4)
            if native and "fusion_off" in med else None,
            "adaptive": {"native_ms": native_ms, "budget_ms": budget,
                         "probe_ms": probe_ms, "picked": best, "final_ms": final},
            "coverage": {"records": len(rows),
                         "configs_ok": sorted({r["config"] for r in rows}),
                         "failures": len([r for r in labels if r["query"] == qid and r["status"] != "ok"])},
        }
        print(qid, out[qid], flush=True)

    p = ROOT / "results" / "stage5" / "coverage.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
