#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：设备边界与传输成本标定。"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402
from ggqo.labels import plan_transfer_bytes  # noqa: E402

CASES = [
    ("lineitem_supplier", "SELECT count(*) FROM lineitem l JOIN supplier s ON l.l_suppkey = s.s_suppkey"),
    ("lineitem_part", "SELECT count(*) FROM lineitem l JOIN part p ON l.l_partkey = p.p_partkey"),
    ("lineitem_partssupp", "SELECT count(*) FROM lineitem l JOIN partsupp ps ON l.l_partkey = ps.ps_partkey AND l.l_suppkey = ps.ps_suppkey"),
    ("lineitem_orders", "SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey = o.o_orderkey"),
]
REPS = 3


def measure(env, prelude, sql):
    vals, sizes = [], []
    for _ in range(REPS):
        res = run_psql(env, "tpch", prelude + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                       timeout_s=180)
        if res.rc != 0:
            return {"error": res.err.strip()[:120]}
        doc = json.loads(res.out)[0]
        vals.append(doc.get("Execution Time"))
        sizes.append(plan_transfer_bytes(doc["Plan"]))
    return {"ms": round(statistics.median(vals), 3),
            "bytes": int(statistics.median(sizes))}


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    out = {"cases": {}}
    for name, sql in CASES:
        gpu = measure(env, ["SET pg_strom.force_device = 'gpu'",
                            "SET max_parallel_workers_per_gather = 0",
                            "SET pg_strom.explain_developer_mode = on",
                            "SET pg_strom.join_order = '1,2'"], sql)
        cpu = measure(env, ["SET pg_strom.enabled = off",
                            "SET max_parallel_workers_per_gather = 0"], sql)
        out["cases"][name] = {"gpu": gpu, "cpu": cpu}
        print(name, gpu, cpu, flush=True)

    points = [(v["gpu"]["bytes"], v["gpu"]["ms"]) for v in out["cases"].values()
              if v["gpu"].get("ms") and v["gpu"].get("bytes")]
    if len(points) >= 2:
        x = np.array([p[0] for p in points], dtype=float) / (1024 * 1024)
        y = np.array([p[1] for p in points], dtype=float)
        slope, intercept = np.polyfit(x, y, 1)
        out["fit"] = {"startup_ms": round(float(intercept), 3),
                      "ms_per_mib": round(float(slope), 4),
                      "mib_per_ms": round(float(1.0 / slope), 2) if slope else None}

    p = ROOT / "results" / "exp2_cost_model" / "transfer.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out.get("fit", {}), ensure_ascii=False))
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
