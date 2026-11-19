#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：配置切换与会话准备开销。"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402

PRELUDE = [
    "SET pg_strom.device_map = 'scan:1=gpu;scan:2=gpu;scan:3=gpu;join:1,2=gpu;join:1,2,3=gpu'",
    "SET pg_strom.join_order = '1,2,3'",
    "SET pg_strom.pinned_inner_buffer_threshold = '0'",
    "SET enable_mergejoin = 'off'",
    "SET enable_nestloop = 'off'",
    "SET pg_strom.enable_gpucache = 'on'",
    "SET pg_strom.enable_gpupreagg = 'off'",
    "SET max_parallel_workers_per_gather = 2",
]


def timed(env, stmts, reps=5):
    cmd = [env.psql, "-X", "-q", "-A", "-t", "-p", str(env.port), "-d", "tpch"]
    for s in stmts:
        cmd += ["-c", s]
    vals = []
    for _ in range(reps):
        t0 = time.monotonic()
        subprocess.run(cmd, capture_output=True, text=True)
        vals.append((time.monotonic() - t0) * 1000)
    return round(statistics.median(vals), 2)


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    base = timed(env, ["SELECT 1"])
    with_prelude = timed(env, PRELUDE + ["SELECT 1"])
    out = {"baseline_session_ms": base,
           "with_prelude_ms": with_prelude,
           "config_overhead_ms": round(with_prelude - base, 2),
           "statements": len(PRELUDE)}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (ROOT / "results/stage9/config_overhead.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
