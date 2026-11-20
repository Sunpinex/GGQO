#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：放置网格候选在独立测试集上的评估。

对每条查询：原生 3 次；16 种放置组合各 1 次；B4 四种单因素放置各 1 次；
选中方案与 B4 最优各 3 次复核；结果摘要校验。
结果：results/stage11/grid_eval_independent.json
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


def run(env, sql, stmts):
    res = run_psql(env, "tpcds", stmts +
                   [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=180)
    if res.rc != 0:
        raise RuntimeError(res.err.strip().splitlines()[0][:100])
    return round(json.loads(res.out)[0]["Execution Time"], 1)


def grid_stmts(dev, fusion, preagg, par):
    return [f"SET statement_timeout='120s'",
            f"SET pg_strom.force_device = '{dev}'",
            f"SET pg_strom.enable_fusion = '{fusion}'",
            f"SET pg_strom.enable_gpupreagg = '{preagg}'",
            f"SET max_parallel_workers_per_gather = {par}"]


def main() -> int:
    env = load_env(ROOT / "configs/server.yaml")
    data = json.loads((ROOT / "results/exp6_independent/tpcds_eval_independent.json").read_text())
    cases = [c for c in data["cases"] if c.get("delta_pct") is not None]
    out_path = ROOT / "results/exp7_grid/grid_eval_independent.json"
    out = {"cases": []}
    if out_path.exists():
        prev = json.loads(out_path.read_text())
        out["cases"] = [c for c in prev.get("cases", []) if c.get("grid_ms")]
    done = {c["query"] for c in out["cases"]}
    for c in cases:
        name = c["query"]
        if name in done:
            continue
        sql = (SRC / f"{name}.sql").read_text()
        base = ["SET statement_timeout='120s'"]
        native = round(statistics.median([run(env, sql, base) for _ in range(3)]), 1)
        grid = {}
        for dev in ("cpu", "gpu"):
            for fusion in ("on", "off"):
                for preagg in ("on", "off"):
                    for par in ("0", "4"):
                        key = f"{dev}|{fusion}|{preagg}|{par}"
                        try:
                            grid[key] = run(env, sql, grid_stmts(dev, fusion, preagg, par))
                        except Exception:
                            pass
        b4 = {}
        for arm, extra in (("cpu", "SET pg_strom.force_device = 'cpu'"),
                           ("gpu", "SET pg_strom.force_device = 'gpu'"),
                           ("par_off", "SET max_parallel_workers_per_gather = 0"),
                           ("fusion_off", "SET pg_strom.enable_fusion = 'off'")):
            try:
                b4[arm] = run(env, sql, base + [extra])
            except Exception:
                pass
        if not grid or not b4:
            out["cases"].append({"query": name, "error": "no-candidate"})
            continue
        gkey = min(grid, key=grid.get)
        bkey = min(b4, key=b4.get)
        dev, fusion, preagg, par = gkey.split("|")
        g_stmts = grid_stmts(dev, fusion, preagg, par)
        b_stmts = base + [{"cpu": "SET pg_strom.force_device = 'cpu'",
                           "gpu": "SET pg_strom.force_device = 'gpu'",
                           "par_off": "SET max_parallel_workers_per_gather = 0",
                           "fusion_off": "SET pg_strom.enable_fusion = 'off'"}[bkey]]
        grid_ms = round(statistics.median([run(env, sql, g_stmts) for _ in range(3)]), 1)
        b4_ms = round(statistics.median([run(env, sql, b_stmts) for _ in range(3)]), 1)
        n0, h0, _ = result_digest(env, "tpcds", sql, base)
        n1, h1, _ = result_digest(env, "tpcds", sql, g_stmts)
        rec = {"query": name, "native_ms": native,
               "grid_key": gkey, "grid_select_ms": grid[gkey], "grid_ms": grid_ms,
               "b4_key": bkey, "b4_select_ms": b4[bkey], "b4_ms": b4_ms,
               "grid_pct": round((grid_ms / native - 1) * 100, 2),
               "b4_pct": round((b4_ms / native - 1) * 100, 2),
               "result_equal": (n0 == n1 and h0 == h1)}
        out["cases"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                            encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
