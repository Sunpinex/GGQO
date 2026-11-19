#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：冷态读取用磁盘扇区计数实测。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
QUERIES = [3, 5, 10, 14]


def sectors_read():
    total = 0
    with open("/proc/diskstats") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 6:
                continue
            name = parts[2]
            if name in ("sda", "sdb", "sdc", "sdd") or \
               (name.startswith("nvme") and name.endswith("n1")):
                total += int(parts[5])
    return total


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    out = {"cases": []}
    for q in QUERIES:
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")
        before = sectors_read()
        cmd = [env.psql, "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1",
               "-p", str(env.port), "-d", "tpch",
               "-c", "SET pg_strom.enable_gpucache = 'off'",
               "-c", "SET max_parallel_workers_per_gather = 0",
               "-c", f"EXPLAIN (ANALYZE) {sql}"]
        subprocess.run(cmd, capture_output=True, text=True)
        after = sectors_read()
        mib = (after - before) * 512 / (1024 * 1024)
        out["cases"].append({"query": q, "disk_read_mib": round(mib, 2),
                             "sectors": after - before})
        print(json.dumps(out["cases"][-1], ensure_ascii=False), flush=True)
    (ROOT / "results/stage9/disk_cold.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
