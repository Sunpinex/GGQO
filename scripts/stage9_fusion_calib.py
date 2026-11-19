#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9 补充：融合开/关的配对标定（单卡、随机交错）。

七条开发集查询，固定全 GPU、升序、串行；融合按边界开关
（pg_strom.fusion_map）取开或关，各五次随机交错取中位；
同时记录 GpuJoin 缓冲区字节与是否出现 GpuPreAgg。
结果：results/stage9/fusion_calib.json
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
sys.path.insert(0, str(ROOT / "scripts"))

from stage9_coverage import CASES  # noqa: E402

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
REPS = 5
SEED = 20261118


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


def has_preagg(plan):
    stack = [plan]
    while stack:
        node = stack.pop()
        if "GpuPreAgg" in str(node.get("Node Type", "")):
            return True
        stack.extend(node.get("Plans", []) or [])
    return False


def main() -> int:
    env = load_env(ROOT / "configs/server.yaml")
    tuned = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = ["SET statement_timeout = '120s'",
            "SET pg_strom.join_order_penalty = 'off'"] + [
        f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()]
    out = {"protocol": {"reps": REPS, "seed": SEED, "mode": "单卡开源",
                        "fusion": "pg_strom.fusion_map 按边界开关"},
           "cases": []}
    for q, (tables, _preds) in CASES.items():
        n = len(tables)
        scan = ";".join(f"scan:{i + 1}=gpu" for i in range(n))
        joins = ";".join("join:" + ",".join(str(k + 1) for k in range(i + 1)) + "=gpu"
                         for i in range(1, n))
        common = base + [
            f"SET pg_strom.device_map = '{scan + ';' + joins if joins else scan}'",
            f"SET pg_strom.join_order = '{','.join(str(i + 1) for i in range(n))}'",
            "SET max_parallel_workers_per_gather = 0",
            "SET pg_strom.enable_fusion = 'on'",
            "SET pg_strom.enable_gpupreagg = 'on'",
        ]
        relids = ",".join(str(i + 1) for i in range(n))
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")
        arms = {"on": common + [f"SET pg_strom.fusion_map = '{relids}=on'"],
                "off": common + [f"SET pg_strom.fusion_map = '{relids}=off'"]}
        seq = [name for name in arms for _ in range(REPS)]
        random.Random(SEED + q).shuffle(seq)
        rows = {"on": [], "off": []}
        for name in seq:
            res = run_psql(env, "tpch", arms[name] +
                           [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=150)
            if res.rc != 0:
                rows[name].append({"error": res.err.strip()[:120]})
                continue
            doc = json.loads(res.out)[0]
            total, peak = buffers(doc["Plan"])
            rows[name].append({"ms": round(doc["Execution Time"], 1),
                               "buf_max_mib": round(peak / 1024 ** 2, 2),
                               "preagg": has_preagg(doc["Plan"])})
        rec = {"query": q, "tables": n, "runs": rows}
        for name in ("on", "off"):
            ok = [r for r in rows[name] if "ms" in r]
            rec[name] = {
                "ms_median": round(statistics.median(r["ms"] for r in ok), 1) if ok else None,
                "buf_max_mib": max((r["buf_max_mib"] for r in ok), default=None),
                "preagg": any(r["preagg"] for r in ok) if ok else None}
        if rec["on"]["ms_median"] and rec["off"]["ms_median"]:
            rec["ratio_on_over_off"] = round(rec["on"]["ms_median"] / rec["off"]["ms_median"], 4)
        out["cases"].append(rec)
        print(json.dumps({k: rec[k] for k in ("query", "tables", "on", "off",
                                              "ratio_on_over_off")},
                         ensure_ascii=False), flush=True)
    (ROOT / "results/stage9").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/stage9/fusion_calib.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
