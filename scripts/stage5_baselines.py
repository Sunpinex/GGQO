#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 5：从标签集计算基线，并实现自适应运行时放置。"""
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
QUERIES = [("tpch_q5", 5, 6), ("tpch_q9", 9, 6), ("tpch_q10", 10, 4)]


def ms(env, prelude, sql):
    res = run_psql(env, "tpch", prelude + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                   timeout_s=120)
    if res.rc != 0:
        return None
    return json.loads(res.out)[0].get("Execution Time")


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuned = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = ["SET statement_timeout = '120s'"] + [
        f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()
    ]
    labels = [json.loads(l) for l in
              (ROOT / "results" / "stage5" / "labels.jsonl").read_text().splitlines()
              if l.strip() and json.loads(l).get("status") == "ok"]

    out = {}
    for qid, num, n in QUERIES:
        sql = (TPCH / f"tpch-{num:02d}.sql").read_text(encoding="utf-8")
        fwd = ",".join(str(i) for i in range(1, n + 1))
        rot = ",".join(str(i) for i in list(range(2, n + 1)) + [1])
        med = {}
        for cfg in ("native", "cpu", "gpu", "par_off", "fusion_off",
                    "order_fwd", "order_rev", "order_rot"):
            vals = [r["exec_ms"] for r in labels if r["query"] == qid and r["config"] == cfg]
            if vals:
                med[cfg] = statistics.median(vals)
        oracle = min(med.values()) if med else None

        # 自适应运行时放置：先跑原生，再探测三个候选，取实测最好
        probes = [
            ("native", []),
            ("order_fwd", [f"SET pg_strom.join_order = '{fwd}'"]),
            ("order_rot", [f"SET pg_strom.join_order = '{rot}'"]),
            ("par_off", ["SET max_parallel_workers_per_gather = 0"]),
        ]
        probe_ms = {}
        for name, prelude in probes:
            probe_ms[name] = ms(env, base + prelude, sql)
        valid = {k: v for k, v in probe_ms.items() if v}
        best = min(valid, key=lambda k: valid[k])
        final = ms(env, base + dict(probes)[best], sql)

        out[qid] = {
            "medians": med,
            "oracle_best": oracle,
            "oracle_config": min(med, key=lambda k: med[k]) if med else None,
            "adaptive": {"probe_ms": probe_ms, "picked": best,
                         "final_ms": final,
                         "probe_cost_ms": sum(v for v in valid.values() if v)},
        }
        print(qid, out[qid], flush=True)

    p = ROOT / "results" / "stage5" / "baselines.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
