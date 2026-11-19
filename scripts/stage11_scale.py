#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：尺度稳健性（TPC-H SF10）。"""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402
from ggqo.labels import plan_pinned  # noqa: E402
from ggqo.representation import QueryGraph  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
CASES = {
    3: (["customer", "orders", "lineitem"], {(0, 1): "k", (1, 2): "k"}),
    6: (["lineitem"], {}),
    10: (["customer", "orders", "lineitem", "nation"],
         {(0, 1): "k", (1, 2): "k", (0, 3): "k"}),
}
SPEC = importlib.util.spec_from_file_location(
    "stage8_inject", Path(__file__).with_name("stage8_inject.py"))
INJECT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INJECT)


def prelude(base, tables, order, fusion, preagg, pinned):
    n = len(tables)
    scan = ";".join(f"scan:{i + 1}=gpu" for i in range(n))
    parts = [f"SET pg_strom.device_map = '{scan}'"]
    if n > 1:
        joins = ";".join("join:" + ",".join(str(k + 1) for k in order[:i + 1]) + "=gpu"
                         for i in range(1, n))
        parts.append(f"SET pg_strom.device_map = '{scan + ';' + joins}'")
        parts.append(f"SET pg_strom.join_order = "
                     f"'{','.join(str(i + 1) for i in order)}'")
    return base + parts + [
        f"SET pg_strom.pinned_inner_buffer_threshold = '{pinned}'",
        "SET enable_mergejoin = 'off'", "SET enable_nestloop = 'off'",
        "SET pg_strom.enable_gpucache = 'on'",
        f"SET pg_strom.enable_fusion = '{'on' if fusion else 'off'}'",
        f"SET pg_strom.enable_gpupreagg = '{'on' if preagg else 'off'}'",
        "SET max_parallel_workers_per_gather = 0",
    ]


def run(env, sql, stmts):
    res = run_psql(env, "tpch10", stmts +
                   [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=600)
    if res.rc != 0:
        raise RuntimeError(res.err.strip()[:120])
    doc = json.loads(res.out)[0]
    return doc["Execution Time"], doc["Plan"]


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    out = {"db": "tpch10", "cases": []}
    for q, (tables, preds) in CASES.items():
        graph = QueryGraph(tables, preds)
        order = list(range(len(tables)))
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")
        native = []
        for _ in range(3):
            ms, _ = run(env, sql, base)
            native.append(ms)
        native = round(statistics.median(native), 1)
        n0, h0, _ = result_digest(env, "tpch10", sql, base)
        probes = []
        for fusion in (False, True):
            for preagg in (False, True):
                for pinned in ("0", "2MB"):
                    stmts = prelude(base, tables, order, fusion, preagg, pinned)
                    try:
                        ms, plan = run(env, sql, stmts)
                        probes.append({"fusion": fusion, "preagg": preagg,
                                       "pinned": pinned, "ms": round(ms, 1),
                                       "gpu": json.dumps(plan).count("Gpu"),
                                       "stmts": stmts, "plan_pinned": plan_pinned(plan)})
                    except Exception as exc:
                        probes.append({"fusion": fusion, "preagg": preagg,
                                       "pinned": pinned, "error": str(exc)[:120]})
        ok = [p for p in probes if p.get("ms") and p.get("gpu", 0) > 0]
        rec = {"query": q, "native_ms": native, "probes": len(probes),
               "gpu_probes": len(ok),
               "max_gpu_nodes": max((p.get("gpu", 0) for p in probes), default=0)}
        if ok:
            best = min(ok, key=lambda p: p["ms"])
            vals = [run(env, sql, best["stmts"])[0] for _ in range(3)]
            warm = round(statistics.median(vals), 1)
            n1, h1, _ = result_digest(env, "tpch10", sql, best["stmts"])
            rec.update({"best": {k: best[k] for k in ("fusion", "preagg", "pinned")},
                        "best_ms": warm,
                        "delta_pct": round((warm / native - 1) * 100, 2),
                        "fallback": warm > native,
                        "result_equal": h0 == h1 and n0 == n1})
        else:
            rec.update({"fallback": True, "reason": "no-gpu-plan"})
        out["cases"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    p = ROOT / "results/stage11"
    p.mkdir(parents=True, exist_ok=True)
    (p / "scale.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
