#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：驻留与显存标定。"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402
from ggqo.labels import plan_transfer_bytes  # noqa: E402

CASES = [
    ("build_part_9mb", "SELECT count(*) FROM lineitem l JOIN part p ON l.l_partkey = p.p_partkey"),
    ("build_partsupp_43mb", "SELECT count(*) FROM lineitem l JOIN partsupp ps ON l.l_partkey = ps.ps_partkey AND l.l_suppkey = ps.ps_suppkey"),
    ("build_orders_80mb", "SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey = o.o_orderkey"),
    ("build_lineitem_big", "SELECT count(*) FROM orders o JOIN lineitem l ON o.o_orderkey = l.l_orderkey"),
]
REPS = 2


class GpuSampler:
    def __init__(self, interval_ms: int = 20):
        self.proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
             "-i", "0", "-lms", str(interval_ms)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.peak = 0
        self.base = 0
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        first = True
        for line in self.proc.stdout:
            if self._stop:
                break
            try:
                value = int(line.strip())
            except ValueError:
                continue
            if first:
                self.base = value
                first = False
            self.peak = max(self.peak, value)

    def stop(self):
        self._stop = True
        self.proc.terminate()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self._thread.join(timeout=3)
        return max(0, self.peak - self.base)


def run_one(env, sql):
    prelude = ["SET statement_timeout = '120s'",
               "SET pg_strom.force_device = 'gpu'",
               "SET max_parallel_workers_per_gather = 0",
               "SET pg_strom.explain_developer_mode = on",
               "SET pg_strom.join_order = '1,2'"]
    sampler = GpuSampler()
    t0 = time.time()
    res = run_psql(env, "tpch", prelude + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                   timeout_s=180)
    wall = round((time.time() - t0) * 1000, 1)
    peak = sampler.stop()
    if res.rc != 0:
        return {"error": res.err.strip()[:120], "peak_mib": peak}
    doc = json.loads(res.out)[0]
    return {"ms": doc.get("Execution Time"), "wall_ms": wall, "peak_mib": peak,
            "bytes": plan_transfer_bytes(doc["Plan"])}


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    out = {"cases": {}}
    for name, sql in CASES:
        runs = [run_one(env, sql) for _ in range(REPS)]
        ok = [r for r in runs if "ms" in r]
        out["cases"][name] = {
            "runs": runs,
            "ms": round(sum(r["ms"] for r in ok) / len(ok), 1) if ok else None,
            "peak_mib": max((r.get("peak_mib", 0) for r in runs), default=0),
            "bytes": max((r.get("bytes", 0) for r in runs), default=0),
        }
        print(name, out["cases"][name], flush=True)
    p = ROOT / "results" / "exp2_cost_model" / "memory.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
