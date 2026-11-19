#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 4 补充：显存档的可核实计数。

对 M01–M03（以及 T01–T03 作对照）解析计划里的 GpuJoin buffer usage，
记录构建侧字节、求和、最大值与 GPU 显存占比。
结果：results/stage4/memory_metrics.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from stage4_smoke import QUERIES, load_sql  # noqa: E402

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

GPU_MIB = 49140.0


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
    base = ["SET statement_timeout = '300s'",
            "SET pg_strom.join_order_penalty = 'off'"] + [
        f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()]
    smoke = {q["id"]: q for q in QUERIES}
    smoke["M03"] = {"id": "M03", "bench": "tpch10", "db": "tpch10", "sql":
                    "SELECT count(*) AS n FROM orders o JOIN lineitem l "
                    "ON o.o_orderkey = l.l_orderkey "
                    "WHERE o.o_orderdate >= DATE '1998-11-01' "
                    "AND o.o_orderdate < DATE '1999-01-01'"}
    out = {"gpu_mib": GPU_MIB, "cases": []}
    for qid in ("M01", "M02", "M03", "T01", "T02", "T03"):
        q = smoke[qid]
        sql = load_sql(q)
        res = run_psql(env, q["db"], base +
                       [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=330)
        if res.rc != 0:
            out["cases"].append({"query": qid, "error": res.err.strip()[:160]})
            continue
        doc = json.loads(res.out)[0]
        total, peak = buffers(doc["Plan"])
        rec = {"query": qid, "tier": "memory" if qid.startswith("M") else "transfer",
               "build_side_sum_mib": round(total / 1024 ** 2, 2),
               "build_side_max_mib": round(peak / 1024 ** 2, 2),
               "vram_ratio": round(peak / 1024 ** 2 / GPU_MIB, 4),
               "exec_ms": round(doc["Execution Time"], 1)}
        out["cases"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    (ROOT / "results/stage4/memory_metrics.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
