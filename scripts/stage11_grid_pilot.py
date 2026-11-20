#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：放置网格试点。

B4 只测四个单因素放置；本脚本在原生结构上测
设备（cpu/gpu）× 融合（开/关）× 预聚合（开/关）× 并行（0/默认）共 16 种组合，
看能否稳定超过 B4。取独立测试集中原生较快的查询做试点。
结果：results/stage11/grid_pilot.json
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path("/home/xsy/GGQO/repo")
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402

SRC = Path(__file__).resolve().parent.parent / "data" / "tpcds_queries"
PILOT = 10


def run(env, sql, stmts):
    res = run_psql(env, "tpcds", stmts +
                   [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=120)
    if res.rc != 0:
        raise RuntimeError(res.err.strip().splitlines()[0][:100])
    return round(json.loads(res.out)[0]["Execution Time"], 1)


def main() -> int:
    env = load_env(ROOT / "configs/server.yaml")
    data = json.loads((ROOT / "results/exp6_independent/tpcds_eval_independent.json").read_text())
    cases = [c for c in data["cases"]
             if c.get("native_ms") and c["native_ms"] < 300 and c.get("delta_pct") is not None]
    cases = cases[:PILOT]
    out = {"pilot": len(cases), "cases": []}
    for c in cases:
        name = c["query"]
        sql = (SRC / f"{name}.sql").read_text()
        base = ["SET statement_timeout='60s'"]
        native = round(statistics.median([run(env, sql, base) for _ in range(3)]), 1)
        grid = {}
        for dev in ("cpu", "gpu"):
            for fusion in ("on", "off"):
                for preagg in ("on", "off"):
                    for par in ("0", "4"):
                        stmts = base + [
                            f"SET pg_strom.force_device = '{dev}'",
                            f"SET pg_strom.enable_fusion = '{fusion}'",
                            f"SET pg_strom.enable_gpupreagg = '{preagg}'",
                            f"SET max_parallel_workers_per_gather = {par}",
                        ]
                        key = f"{dev}|fusion={fusion}|preagg={preagg}|par={par}"
                        try:
                            grid[key] = run(env, sql, stmts)
                        except Exception:
                            grid[key] = None
        valid = {k: v for k, v in grid.items() if v}
        b4_arms = {}
        for arm, extra in (("cpu", ["SET pg_strom.force_device = 'cpu'"]),
                           ("gpu", ["SET pg_strom.force_device = 'gpu'"]),
                           ("par_off", ["SET max_parallel_workers_per_gather = 0"]),
                           ("fusion_off", ["SET pg_strom.enable_fusion = 'off'"])):
            try:
                b4_arms[arm] = run(env, sql, base + extra)
            except Exception:
                b4_arms[arm] = None
        b4_valid = {k: v for k, v in b4_arms.items() if v}
        best_grid = min(valid, key=valid.get) if valid else None
        best_b4 = min(b4_valid, key=b4_valid.get) if b4_valid else None
        rec = {"query": name, "native_ms": native, "b4_arms": b4_arms,
               "best_b4": best_b4, "best_b4_ms": b4_valid.get(best_b4) if best_b4 else None,
               "best_grid": best_grid, "best_grid_ms": valid.get(best_grid) if best_grid else None,
               "grid_n": len(valid)}
        if rec["best_b4_ms"] and rec["best_grid_ms"]:
            rec["grid_vs_b4_pct"] = round((rec["best_grid_ms"] / rec["best_b4_ms"] - 1) * 100, 2)
        out["cases"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        (ROOT / "results/exp7_grid/grid_pilot.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    gains = [c["grid_vs_b4_pct"] for c in out["cases"] if c.get("grid_vs_b4_pct") is not None]
    if gains:
        summary = {"n": len(gains), "median_pct": round(statistics.median(gains), 2),
                   "wins": sum(1 for g in gains if g < 0)}
        print(json.dumps(summary, ensure_ascii=False))
        out["summary"] = summary
        (ROOT / "results/exp7_grid/grid_pilot.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
