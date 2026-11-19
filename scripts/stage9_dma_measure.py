#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：NVML PCIe 吞吐积分，实测 DMA 传输字节。"""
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
QUERIES = [3, 5, 6, 10, 12, 14, 19]


def nvml():
    lib = ctypes.CDLL("libnvidia-ml.so.1")
    lib.nvmlInit_v2()
    cnt = ctypes.c_uint()
    lib.nvmlDeviceGetCount_v2(ctypes.byref(cnt))
    handles = []
    for i in range(cnt.value):
        h = ctypes.c_void_p()
        lib.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h))
        handles.append(h)
    return lib, handles


def tx_kb(lib, handle):
    v = ctypes.c_uint()
    rc = lib.nvmlDeviceGetPcieThroughput(handle, 0, ctypes.byref(v))
    return v.value if rc == 0 else 0


def one_run(env, sql, lib, handles):
    cmd = [env.psql, "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1",
           "-p", str(env.port), "-d", "tpch", "-c", f"EXPLAIN (ANALYZE) {sql}"]
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    acc = [0.0] * len(handles)
    samples = 0
    last = time.monotonic()
    while proc.poll() is None:
        now = time.monotonic()
        dt = now - last
        last = now
        for i, h in enumerate(handles):
            acc[i] += tx_kb(lib, h) * 1024.0 * dt
        samples += 1
        time.sleep(0.005)
    proc.communicate()
    return sum(acc) / (1024 * 1024), (time.monotonic() - t0) * 1000, samples


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    lib, handles = nvml()
    out = {"method": "NVML PCIe TX KB/s integrated at 5ms", "cases": []}
    for q in QUERIES:
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")
        vals, walls, samples = [], [], []
        for _ in range(3):
            mib, wall, n = one_run(env, sql, lib, handles)
            vals.append(mib)
            walls.append(wall)
            samples.append(n)
        out["cases"].append({"query": q,
                             "tx_mib": round(statistics.median(vals), 2),
                             "wall_ms": round(statistics.median(walls), 1),
                             "samples": samples})
        print(json.dumps(out["cases"][-1], ensure_ascii=False), flush=True)
    (ROOT / "results/stage9/dma_measured.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
