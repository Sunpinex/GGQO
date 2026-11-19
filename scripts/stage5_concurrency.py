#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 5：并发测量与峰值显存采样。"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402

TPCH = Path("/home/xsy/GGQO/tpchgen/queries")
QUERIES = {"q5": 5, "q9": 9, "q10": 10}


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


def start_query(env, sql, prelude):
    cmd = [env.psql, "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1",
           "-p", str(env.port), "-d", "tpch"]
    for stmt in prelude + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"]:
        cmd += ["-c", stmt]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def finish(proc):
    out, err = proc.communicate()
    if proc.returncode != 0:
        return {"error": err.strip()[:120]}
    doc = json.loads(out)[0]
    return {"exec_ms": doc.get("Execution Time"), "planning_ms": doc.get("Planning Time")}


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuned = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    prelude = ["SET statement_timeout = '120s'"] + [
        f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()]

    texts = {name: (TPCH / f"tpch-{num:02d}.sql").read_text(encoding="utf-8")
             for name, num in QUERIES.items()}
    patterns = [("single_q5", ["q5"]), ("single_q9", ["q9"]), ("single_q10", ["q10"]),
                ("pair_q5_q9", ["q5", "q9"]), ("pair_q9_q10", ["q9", "q10"]),
                ("pair_q5_q10", ["q5", "q10"]), ("triple", ["q5", "q9", "q10"])]
    out = {"patterns": []}

    for name, members in patterns:
        for rep in (1, 2):
            sampler = GpuSampler()
            started = time.time()
            procs = {m: start_query(env, texts[m], prelude) for m in members}
            results = {m: finish(procs[m]) for m in members}
            wall_ms = round((time.time() - started) * 1000, 1)
            peak = sampler.stop()
            entry = {"pattern": name, "members": members, "rep": rep,
                     "wall_ms": wall_ms, "peak_mib": peak,
                     "per_query": results}
            out["patterns"].append(entry)
            print(name, rep, wall_ms, peak, results, flush=True)

    singles = {}
    for entry in out["patterns"]:
        if len(entry["members"]) == 1 and "exec_ms" in entry["per_query"][entry["members"][0]]:
            singles.setdefault(entry["members"][0], []).append(
                entry["per_query"][entry["members"][0]]["exec_ms"])
    baseline = {k: statistics.median(v) for k, v in singles.items()}
    for entry in out["patterns"]:
        if len(entry["members"]) > 1:
            entry["slowdown"] = {
                m: round(entry["per_query"][m]["exec_ms"] / baseline[m], 3)
                for m in entry["members"]
                if "exec_ms" in entry["per_query"][m] and m in baseline}
    out["isolated_median"] = baseline

    p = ROOT / "results" / "stage5" / "concurrency.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
