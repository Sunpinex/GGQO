#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：用 NVML PCIe 吞吐计数器实测传输字节。"""
from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
QUERIES = [3, 5, 10, 14]

NVML_TX = 0
NVML_RX = 1


def nvml():
    lib = ctypes.CDLL("libnvidia-ml.so.1")
    lib.nvmlInit_v2()
    count = ctypes.c_uint()
    lib.nvmlDeviceGetCount_v2(ctypes.byref(count))
    handles = []
    for i in range(count.value):
        h = ctypes.c_void_p()
        lib.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h))
        handles.append(h)
    return lib, handles


def throughput(lib, handle, counter):
    val = ctypes.c_uint()
    rc = lib.nvmlDeviceGetPcieThroughput(handle, counter, ctypes.byref(val))
    return (val.value if rc == 0 else None), rc


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    lib, handles = nvml()
    # 可用性检查
    probe = [throughput(lib, h, NVML_TX) for h in handles[:1]]
    if probe[0][0] is None:
        print("NVML-PCIE-THROUGHPUT-UNAVAILABLE", probe[0][1])
        return 1
    out = {"counter": "NVML_PCIE_UTIL_TX_BYTES (KB/s integrated)", "cases": []}
    for q in QUERIES:
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")
        cmd = [env.psql, "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1",
               "-p", str(env.port), "-d", "tpch",
               "-c", f"EXPLAIN (ANALYZE) {sql}"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        tx_bytes = [0.0] * len(handles)
        samples = 0
        last = time.monotonic()
        while proc.poll() is None:
            now = time.monotonic()
            dt = now - last
            last = now
            for i, h in enumerate(handles):
                val, _ = throughput(lib, h, NVML_TX)
                if val:
                    tx_bytes[i] += val * 1024.0 * dt
            samples += 1
            time.sleep(0.02)
        out_, err = proc.communicate()
        total = sum(tx_bytes)
        out["cases"].append({"query": q, "samples": samples,
                             "tx_mib": round(total / (1024 * 1024), 2),
                             "per_gpu_mib": [round(v / (1024 * 1024), 2) for v in tx_bytes]})
        print(json.dumps(out["cases"][-1], ensure_ascii=False), flush=True)
    (ROOT / "results/stage9/dma_nvml.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
