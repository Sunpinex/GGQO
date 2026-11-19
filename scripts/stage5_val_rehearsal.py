#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 5：验证集预演（q3、q11、q18）。"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402

TPCH = Path("/home/xsy/GGQO/tpchgen/queries")
QUERIES = [("tpch_q3", 3, 3), ("tpch_q11", 11, 3)]
REPS = 3


def configs_for(n: int) -> dict:
    fwd = ",".join(str(i) for i in range(1, n + 1))
    rev = ",".join(str(i) for i in range(n, 0, -1))
    rot = ",".join(str(i) for i in list(range(2, n + 1)) + [1])
    return {
        "native": [],
        "cpu": ["SET pg_strom.force_device = 'cpu'"],
        "gpu": ["SET pg_strom.force_device = 'gpu'"],
        "order_fwd": [f"SET pg_strom.join_order = '{fwd}'"],
        "order_rev": [f"SET pg_strom.join_order = '{rev}'"],
        "order_rot": [f"SET pg_strom.join_order = '{rot}'"],
        "fusion_off": ["SET pg_strom.enable_fusion = off"],
        "par_off": ["SET max_parallel_workers_per_gather = 0"],
        "gpucache_off": ["SET pg_strom.enable_gpucache = off"],
        "scan_cpu": ["SET pg_strom.device_map = 'scan:1=cpu'"],
    }


def measure(env, prelude, sql):
    res = run_psql(env, "tpch", prelude + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                   timeout_s=120)
    if res.rc != 0:
        return None
    return json.loads(res.out)[0].get("Execution Time")


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuned = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = ["SET statement_timeout = '60s'"] + [
        f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()]

    out = {}
    for qid, num, n in QUERIES:
        sql = (TPCH / f"tpch-{num:02d}.sql").read_text(encoding="utf-8")
        baseline_n, baseline_hash, _ = result_digest(env, "tpch", sql, base)
        medians, mismatches = {}, []
        for name, prelude in configs_for(n).items():
            vals = []
            for _ in range(REPS):
                value = measure(env, base + prelude, sql)
                if value is not None:
                    vals.append(value)
            if vals:
                medians[name] = round(statistics.median(vals), 1)
            got_n, got_hash, _ = result_digest(env, "tpch", sql, base + prelude)
            if got_hash != baseline_hash:
                mismatches.append(name)
        vals = list(medians.values())
        native = medians.get("native")
        adaptive_probes = {}
        for name in ("order_fwd", "order_rot", "par_off"):
            adaptive_probes[name] = medians.get(name)
        best_probe = min((v for v in adaptive_probes.values() if v), default=None)
        out[qid] = {
            "n_relids": n,
            "medians": medians,
            "oracle_ms": min(vals) if vals else None,
            "gap_vs_native": round(1 - min(vals) / native, 4) if vals and native else None,
            "result_mismatches": mismatches,
            "adaptive_probe_best": best_probe,
            "adaptive_gap_vs_native": round(1 - best_probe / native, 4)
            if best_probe and native else None,
        }
        print(qid, out[qid], flush=True)

    p = ROOT / "results" / "stage5" / "val_rehearsal.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
