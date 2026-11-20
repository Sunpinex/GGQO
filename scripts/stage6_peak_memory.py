#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：按进程的聚合峰值显存。"""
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

QUERIES = [
    ("group_2400", "SELECT o_orderdate, count(*) FROM orders GROUP BY 1 ORDER BY 2 DESC LIMIT 10"),
    ("group_150k", "SELECT o_custkey, count(*) FROM orders GROUP BY 1 ORDER BY 2 DESC LIMIT 10"),
    ("group_1_5m", "SELECT l_orderkey, count(*) FROM lineitem GROUP BY 1 ORDER BY 2 DESC LIMIT 10"),
]
REPS = 2


class ProcSampler:
    def __init__(self):
        self.proc = subprocess.Popen(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits", "-lms", "20"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.max_by_pid = {}
        self.first_by_pid = {}
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        for line in self.proc.stdout:
            if self._stop:
                break
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 2:
                continue
            try:
                pid, mem = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            if pid not in self.first_by_pid:
                self.first_by_pid[pid] = mem
                self.max_by_pid[pid] = mem
            else:
                self.max_by_pid[pid] = max(self.max_by_pid[pid], mem)

    def stop(self):
        self._stop = True
        self.proc.terminate()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self._thread.join(timeout=3)
        growth = {pid: self.max_by_pid[pid] - self.first_by_pid[pid]
                  for pid in self.max_by_pid}
        top = sorted(growth.items(), key=lambda kv: kv[1], reverse=True)[:5]
        return [{"pid": pid, "delta_mib": delta,
                 "first_mib": self.first_by_pid[pid],
                 "max_mib": self.max_by_pid[pid]} for pid, delta in top]


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuned = json.loads((ROOT / "results/exp1_structure_gap/tuning_summary.json").read_text())
    prelude = ["SET statement_timeout = '120s'",
               "SET max_parallel_workers_per_gather = 0"] + [
        f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()]

    out = {}
    for name, sql in QUERIES:
        runs = []
        for _ in range(REPS):
            sampler = ProcSampler()
            t0 = time.time()
            res = run_psql(env, "tpch", prelude + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                           timeout_s=180)
            wall = round((time.time() - t0) * 1000, 1)
            top = sampler.stop()
            if res.rc != 0:
                runs.append({"error": res.err.strip()[:100], "top": top})
                continue
            doc = json.loads(res.out)[0]
            runs.append({"ms": doc.get("Execution Time"), "wall_ms": wall, "top": top})
        out[name] = runs
        print(name, runs, flush=True)

    p = ROOT / "results" / "exp2_cost_model" / "peak_memory.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
