#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：Pinned 开/关的 DMA 与耗时对比。"""
from __future__ import annotations

import ctypes
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402
from ggqo.labels import plan_pinned  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
QUERIES = [3, 5, 10, 14]


def nvml():
    lib = ctypes.CDLL("libnvidia-ml.so.1")
    lib.nvmlInit_v2()
    cnt = ctypes.c_uint()
    lib.nvmlDeviceGetCount_v2(ctypes.byref(cnt))
    hs = []
    for i in range(cnt.value):
        h = ctypes.c_void_p()
        lib.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h))
        hs.append(h)
    return lib, hs


def run(env, sql, prelude, lib, hs):
    cmd = [env.psql, "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1",
           "-p", str(env.port), "-d", "tpch"]
    for s in prelude:
        cmd += ["-c", s]
    cmd += ["-c", f"EXPLAIN (ANALYZE) {sql}"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    acc = [0.0] * len(hs)
    last = time.monotonic()
    while proc.poll() is None:
        now = time.monotonic()
        dt = now - last
        last = now
        for i, h in enumerate(hs):
            v = ctypes.c_uint()
            if lib.nvmlDeviceGetPcieThroughput(h, 0, ctypes.byref(v)) == 0:
                acc[i] += v.value * 1024.0 * dt
        time.sleep(0.005)
    out, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(err.strip()[:120])
    ms = None
    for line in out.splitlines():
        if "Execution Time:" in line:
            ms = float(line.split(":")[1].strip().split()[0])
    return sum(acc) / (1024 * 1024), ms


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    lib, hs = nvml()
    out = {"cases": []}
    for q in QUERIES:
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")
        n0, h0, _ = result_digest(env, "tpch", sql, base)
        rec = {"query": q}
        for label, th in (("off", "0"), ("pinned", "2MB")):
            prelude = base + ["SET max_parallel_workers_per_gather = 0",
                              f"SET pg_strom.pinned_inner_buffer_threshold = '{th}'"]
            try:
                run(env, sql, prelude, lib, hs)  # warmup
                vals, dmas = [], []
                for _ in range(3):
                    dma, ms = run(env, sql, prelude, lib, hs)
                    dmas.append(dma)
                    vals.append(ms)
                doc = json.loads(run_psql(env, "tpch", prelude +
                    [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=240).out)[0]
                n1, h1, _ = result_digest(env, "tpch", sql, prelude)
                rec[label] = {"dma_mib": round(statistics.median(dmas), 2),
                              "ms": round(statistics.median(vals), 1),
                              "pinned": plan_pinned(doc["Plan"]),
                              "equal": h1 == h0 and n1 == n0}
            except Exception as exc:
                rec[label] = {"error": str(exc)[:120]}
        out["cases"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    (ROOT / "results/stage9/pinned_effect.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
