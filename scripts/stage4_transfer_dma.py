#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 4 补充：传输档的真实 PCIe 传输字节与耗时。

对 T01–T03 的物化与非物化两种写法，分别用 NVML 的 PCIe 发送吞吐积分
测实际传输字节，同时记录执行耗时；只统计 GPU0（单卡模式）。
结果：results/stage4/transfer_dma.json
"""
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
sys.path.insert(0, str(ROOT / "scripts"))

from stage4_smoke import QUERIES, load_sql  # noqa: E402

from ggqo.config import load_env  # noqa: E402
from ggqo.plan import summarize  # noqa: E402

REPS = 3
NVML_TX = 0


def nvml():
    lib = ctypes.CDLL("libnvidia-ml.so.1")
    lib.nvmlInit_v2()
    handle = ctypes.c_void_p()
    lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle))
    return lib, handle


def throughput(lib, handle):
    val = ctypes.c_uint()
    rc = lib.nvmlDeviceGetPcieThroughput(handle, NVML_TX, ctypes.byref(val))
    return (val.value if rc == 0 else None), rc


def measure(env, lib, handle, db, setups, sql):
    cmd = [env.psql, "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1",
           "-p", str(env.port), "-d", db]
    for stmt in setups:
        cmd += ["-c", stmt]
    cmd += ["-c", f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    tx_bytes, samples, last = 0.0, 0, time.monotonic()
    while proc.poll() is None:
        now = time.monotonic()
        dt = now - last
        last = now
        val, _ = throughput(lib, handle)
        if val:
            tx_bytes += val * 1024.0 * dt
        samples += 1
    out, err = proc.communicate()
    if proc.returncode != 0:
        return {"error": (err or "")[:160]}
    doc = json.loads(out)[0]
    summary = summarize(doc["Plan"])
    return {"ms": round(doc["Execution Time"], 1),
            "dma_mib": round(tx_bytes / (1024.0 ** 2), 2),
            "samples": samples,
            "gpu": summary["gpu_nodes"]}


def main() -> int:
    env = load_env(ROOT / "configs/server.yaml")
    tuned = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    setups = ["SET statement_timeout = '300s'",
              "SET pg_strom.join_order_penalty = 'off'"] + [
        f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()]
    lib, handle = nvml()
    probe, rc = throughput(lib, handle)
    if probe is None:
        print("NVML-PCIE-THROUGHPUT-UNAVAILABLE", rc)
        return 1
    out = {"counter": "NVML_PCIE_UTIL_TX_BYTES (KB/s integrated, GPU0)",
           "reps": REPS, "cases": []}
    smoke = {q["id"]: q for q in QUERIES}
    for qid in ("T01", "T02", "T03"):
        q = smoke[qid]
        sql = load_sql(q)
        variants = {
            "materialized": sql,
            "not_materialized": sql.replace("AS MATERIALIZED (", "AS NOT MATERIALIZED ("),
        }
        rec = {"query": qid, "db": q["db"], "variants": {}}
        for name, variant in variants.items():
            rows = [measure(env, lib, handle, q["db"], setups, variant)
                    for _ in range(REPS)]
            ok = [r for r in rows if "ms" in r]
            rec["variants"][name] = {
                "runs": rows,
                "ms_median": round(statistics.median(r["ms"] for r in ok), 1) if ok else None,
                "dma_mib_median": (round(statistics.median(r["dma_mib"] for r in ok), 2)
                                   if ok else None)}
        a = rec["variants"].get("materialized", {})
        b = rec["variants"].get("not_materialized", {})
        rec["dma_diff_mib"] = (round(a["dma_mib_median"] - b["dma_mib_median"], 2)
                               if a.get("dma_mib_median") is not None
                               and b.get("dma_mib_median") is not None else None)
        rec["ms_diff"] = (round(a["ms_median"] - b["ms_median"], 1)
                          if a.get("ms_median") is not None
                          and b.get("ms_median") is not None else None)
        out["cases"].append(rec)
        print(json.dumps({k: rec[k] for k in ("query", "dma_diff_mib", "ms_diff")},
                         ensure_ascii=False), flush=True)
    (ROOT / "results/stage4").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/stage4/transfer_dma.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
