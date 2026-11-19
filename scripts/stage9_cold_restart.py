#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：重启清共享缓冲 + fadvise 清页缓存，测冷态与热态 DMA。"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
DATA = Path("/home/xsy/GGQO/pgdata")
RESTART = "/home/xsy/GGQO/restart_db_licensed.sh"
CASES = {3: ["customer", "orders", "lineitem"],
         5: ["customer", "orders", "lineitem", "supplier", "nation", "region"],
         10: ["customer", "orders", "lineitem", "nation"],
         14: ["lineitem", "part"]}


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


def sectors():
    total = 0
    with open("/proc/diskstats") as fh:
        for line in fh:
            p = line.split()
            if len(p) > 5 and p[2] in ("sda", "sdb", "sdc", "sdd"):
                total += int(p[5])
    return total


def relation_files(env, tables):
    paths = set()
    for t in tables:
        res = run_psql(env, "tpch", [f"SELECT pg_relation_filepath('{t}')"])
        if res.rc == 0 and res.out.strip():
            paths.add(res.out.strip())
        res = run_psql(env, "tpch", [
            "SELECT pg_relation_filepath(indexrelid::regclass) FROM pg_index "
            f"WHERE indrelid = '{t}'::regclass"])
        for line in res.out.splitlines():
            if line.strip():
                paths.add(line.strip())
    return paths


def drop_pages(paths):
    n = 0
    for rel in paths:
        base = DATA / rel
        for f in base.parent.glob(base.name + "*"):
            try:
                fd = os.open(f, os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(fd)
                n += 1
            except OSError:
                pass
    return n


def measure(env, sql, lib, hs):
    cmd = [env.psql, "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1",
           "-p", str(env.port), "-d", "tpch",
           "-c", "SET pg_strom.enable_gpucache = 'on'",
           "-c", "SET max_parallel_workers_per_gather = 0",
           "-c", f"EXPLAIN (ANALYZE) {sql}"]
    before = sectors()
    t0 = time.monotonic()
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
    wall = (time.monotonic() - t0) * 1000
    disk = (sectors() - before) * 512 / (1024 * 1024)
    return {"dma_mib": round(sum(acc) / (1024 * 1024), 2),
            "disk_mib": round(disk, 2), "wall_ms": round(wall, 1)}


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    lib, hs = nvml()
    out = {"cases": []}
    for q, tables in CASES.items():
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")
        subprocess.run(["bash", RESTART], check=True, timeout=240,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        files = relation_files(env, tables)
        dropped = drop_pages(files)
        cold = measure(env, sql, lib, hs)
        warm = measure(env, sql, lib, hs)
        out["cases"].append({"query": q, "files_dropped": dropped,
                             "cold": cold, "warm": warm})
        print(json.dumps(out["cases"][-1], ensure_ascii=False), flush=True)
    (ROOT / "results/stage9/cold_restart.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
