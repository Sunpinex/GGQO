#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 4 补充：显存档的可用测量（GPU 连接 + 大构建侧 + Pinned）。

原 M01–M03 未走 GPU 连接（构建侧字节为 0），本脚本改用三条确有 GpuJoin 的查询，
记录构建侧字节、显存占比、Pinned 触发与耗时；原生与两种 GPU 放置各三次随机交错。
结果：results/stage4/memory_tier.json
"""
from __future__ import annotations

import json
import random
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402
from ggqo.labels import plan_pinned  # noqa: E402

GPU_MIB = 49140.0
REPS = 3
SEED = 20261118

CASES = {
    "M1": "SELECT count(*) FROM orders o JOIN lineitem l "
          "ON o.o_orderkey = l.l_orderkey",
    "M2": "SELECT count(*) FROM part p JOIN partsupp ps "
          "ON p.p_partkey = ps.ps_partkey",
    "M3": "SELECT count(*) FROM customer c JOIN orders o "
          "ON c.c_custkey = o.o_custkey",
}
DEVICE_MAP = "scan:1=gpu;scan:2=gpu;join:1,2=gpu"
ARMS = {
    "native": [],
    "gpu_pinned_off": ["SET pg_strom.device_map = '%s'" % DEVICE_MAP,
                       "SET pg_strom.pinned_inner_buffer_threshold = '0'"],
    "gpu_pinned_2mb": ["SET pg_strom.device_map = '%s'" % DEVICE_MAP,
                       "SET pg_strom.pinned_inner_buffer_threshold = '2MB'"],
}


def buffers(plan):
    total, peak, stack = 0, 0, [plan]
    while stack:
        node = stack.pop()
        for key, value in node.items():
            if "GpuJoin buffer usage" in key:
                match = re.match(r"\s*([0-9.]+)\s*(B|KB|MB|GB)", str(value))
                if match:
                    scale = {"B": 1, "KB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3}[match.group(2)]
                    size = int(float(match.group(1)) * scale)
                    total += size
                    peak = max(peak, size)
        stack.extend(node.get("Plans", []) or [])
    return total, peak


def main() -> int:
    env = load_env(ROOT / "configs/server.yaml")
    tuned = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = ["SET statement_timeout = '120s'",
            "SET pg_strom.join_order_penalty = 'off'"] + [
        f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()]
    out = {"protocol": {"reps": REPS, "seed": SEED, "gpu_mib": GPU_MIB,
                        "arms": list(ARMS)}, "cases": []}
    for qid, sql in CASES.items():
        arms = {name: base + extra for name, extra in ARMS.items()}
        sequence = [name for name in arms for _ in range(REPS)]
        random.Random(SEED + sum(ord(c) for c in qid)).shuffle(sequence)
        rows = {name: [] for name in arms}
        for name in sequence:
            res = run_psql(env, "tpch10", arms[name] +
                           [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=150)
            if res.rc != 0:
                rows[name].append({"error": res.err.strip()[:120]})
                continue
            doc = json.loads(res.out)[0]
            total, peak = buffers(doc["Plan"])
            rows[name].append({"ms": round(doc["Execution Time"], 1),
                               "buf_max_mib": round(peak / 1024 ** 2, 2),
                               "pinned": plan_pinned(doc["Plan"])})
        medians = {}
        details = {}
        for name, recs in rows.items():
            ok = [r for r in recs if "ms" in r]
            medians[name] = round(statistics.median(r["ms"] for r in ok), 1) if ok else None
            details[name] = {"runs": recs,
                             "buf_max_mib": max((r["buf_max_mib"] for r in ok), default=None),
                             "pinned": any(r["pinned"] for r in ok)}
        gpu_arms = {k: v for k, v in medians.items()
                    if k.startswith("gpu") and v is not None}
        best = min(gpu_arms, key=gpu_arms.get) if gpu_arms else None
        native_ms = medians.get("native")
        gap = (round(1 - gpu_arms[best] / native_ms, 4)
               if best and native_ms else None)
        n0, h0, _ = result_digest(env, "tpch10", sql, base)
        n1, h1, _ = result_digest(env, "tpch10", sql, arms[best]) if best else (None, None, None)
        rec = {"query": qid, "medians": medians, "details": details,
               "buf_max_mib": details.get("gpu_pinned_off", {}).get("buf_max_mib"),
               "vram_ratio": (round((details["gpu_pinned_off"]["buf_max_mib"] or 0) / GPU_MIB, 4)
                              if details.get("gpu_pinned_off", {}).get("buf_max_mib") is not None
                              else None),
               "pinned_triggered": details.get("gpu_pinned_2mb", {}).get("pinned"),
               "best_gpu_arm": best, "gap": gap,
               "result_equal": (h0 == h1 and n0 == n1) if best else None}
        out["cases"].append(rec)
        print(json.dumps({k: rec[k] for k in
                          ("query", "medians", "buf_max_mib", "vram_ratio",
                           "pinned_triggered", "gap", "result_equal")},
                         ensure_ascii=False), flush=True)
    (ROOT / "results/stage4").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/stage4/memory_tier.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
