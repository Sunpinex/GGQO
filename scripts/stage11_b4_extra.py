#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11 补充：TPC-DS 后 12 条查询的 B4 强解耦基线。

B4：保持原生结构，在 cpu / gpu / par_off / fusion_off 四种放置中取实测最好。
结果：results/stage11/tpcds_b4_extra.json
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path("/home/xsy/GGQO/repo")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from stage11_tpcds_eval import parse, prelude, run  # noqa: E402

from ggqo import search  # noqa: E402
from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest  # noqa: E402
from ggqo.representation import QueryGraph  # noqa: E402

SRC = Path(__file__).resolve().parent.parent / "data" / "tpcds_queries"
REPS = 2


def main() -> int:
    env = load_env(ROOT / "configs/server.yaml")
    extra = json.loads((ROOT / "results/exp6_independent/tpcds_extra.json").read_text())
    names = [c["query"] for c in extra]
    out = {"cases": []}
    for name in names:
        path = SRC / f"{name}.sql"
        if not path.exists():
            out["cases"].append({"query": name, "error": "missing-sql"})
            continue
        sql = path.read_text()
        tables, preds = parse(sql)
        if not tables:
            out["cases"].append({"query": name, "error": "parse"})
            continue
        graph = QueryGraph(tables, preds)
        orders = search.enumerate_orders(graph)
        if not orders:
            out["cases"].append({"query": name, "error": "no-legal-order"})
            continue
        order = sorted(orders, key=lambda o: -len(o))[0]
        base = ["SET statement_timeout='60s'"]
        native = []
        for _ in range(REPS):
            try:
                native.append(run(env, sql, base)[0])
            except Exception:
                continue
        if not native:
            out["cases"].append({"query": name, "error": "native-failed"})
            continue
        native_ms = round(statistics.median(native), 1)
        arms = {
            "cpu": base + ["SET pg_strom.force_device = 'cpu'"],
            "gpu": base + ["SET pg_strom.force_device = 'gpu'"],
            "par_off": prelude(tables, order, True, True, "0") + [
                "SET max_parallel_workers_per_gather = 0"],
            "fusion_off": prelude(tables, order, False, True, "0"),
        }
        cands = {}
        for arm, stmts in arms.items():
            vals = []
            for _ in range(REPS):
                try:
                    vals.append(run(env, sql, stmts)[0])
                except Exception:
                    continue
            cands[arm] = round(statistics.median(vals), 1) if vals else None
        valid = {k: v for k, v in cands.items() if v}
        if not valid:
            out["cases"].append({"query": name, "native_ms": native_ms,
                                 "error": "no-candidate"})
            continue
        best_arm = min(valid, key=valid.get)
        best_ms = valid[best_arm]
        n0, h0, _ = result_digest(env, "tpcds", sql, base)
        n1, h1, _ = result_digest(env, "tpcds", sql, arms[best_arm])
        rec = {"query": name, "native_ms": native_ms, "b4_ms": best_ms,
               "b4_config": best_arm, "candidates": cands,
               "b4_delta_pct": round((best_ms / native_ms - 1) * 100, 2),
               "result_equal": (n0 == n1 and h0 == h1)}
        out["cases"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        (ROOT / "results/exp6_independent/tpcds_b4_extra.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (ROOT / "results/exp6_independent/tpcds_b4_extra.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
