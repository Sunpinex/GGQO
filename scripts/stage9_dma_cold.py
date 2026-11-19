#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：冷态与热态 DMA 对比。"""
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
    proc.communicate()
    return sum(acc) / (1024 * 1024)


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    lib, hs = nvml()
    out = {"cases": []}
    for q in QUERIES:
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")
        rec = {"query": q}
        for mode, flag in (("cold", "off"), ("warm", "on")):
            prelude = base + [f"SET pg_strom.enable_gpucache = '{flag}'",
                              "SET max_parallel_workers_per_gather = 0"]
            vals = [run(env, sql, prelude, lib, hs) for _ in range(3)]
            rec[mode] = {"tx_mib": round(statistics.median(vals), 2),
                         "runs": [round(v, 2) for v in vals]}
        out["cases"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    (ROOT / "results/stage9/dma_cold.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
