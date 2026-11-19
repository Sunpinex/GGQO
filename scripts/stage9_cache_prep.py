#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：缓存预建的离线成本与稳态对比。"""
from __future__ import annotations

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
CASES = {10: ["customer", "orders", "lineitem", "nation"],
         14: ["lineitem", "part"]}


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
    for rel in paths:
        base = DATA / rel
        for f in base.parent.glob(base.name + "*"):
            try:
                fd = os.open(f, os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(fd)
            except OSError:
                pass


def run_cold(env, sql, cache):
    subprocess.run(["bash", RESTART], check=True, timeout=240,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    files = relation_files(env, ["customer", "orders", "lineitem", "nation", "part"])
    drop_pages(files)
    cmd = [env.psql, "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1",
           "-p", str(env.port), "-d", "tpch",
           "-c", "SET max_parallel_workers_per_gather = 0",
           "-c", f"SET pg_strom.enable_gpucache = '{cache}'",
           "-c", f"EXPLAIN (ANALYZE) {sql}"]
    t0 = time.monotonic()
    subprocess.run(cmd, capture_output=True, text=True)
    return (time.monotonic() - t0) * 1000


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    out = {"cases": []}
    for q, tables in CASES.items():
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")
        off = run_cold(env, sql, "off")
        on_cold = run_cold(env, sql, "on")
        # 稳态：缓存已建立
        cmd = [env.psql, "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1",
               "-p", str(env.port), "-d", "tpch",
               "-c", "SET max_parallel_workers_per_gather = 0",
               "-c", "SET pg_strom.enable_gpucache = 'on'",
               "-c", f"EXPLAIN (ANALYZE) {sql}"]
        t0 = time.monotonic()
        subprocess.run(cmd, capture_output=True, text=True)
        warm = (time.monotonic() - t0) * 1000
        out["cases"].append({"query": q,
                             "cold_no_cache_ms": round(off, 1),
                             "cold_with_cache_ms": round(on_cold, 1),
                             "warm_ms": round(warm, 1),
                             "cache_prepare_ms": round(on_cold - off, 1)})
        print(json.dumps(out["cases"][-1], ensure_ascii=False), flush=True)
    (ROOT / "results/stage9/cache_prep.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
