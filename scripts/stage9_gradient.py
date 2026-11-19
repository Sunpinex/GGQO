#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：梯度引导的设备与驻留搜索。"""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo import search  # noqa: E402
from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402
from ggqo.representation import QueryGraph  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
TABLES = {
    3: ["customer", "orders", "lineitem"],
    5: ["customer", "orders", "lineitem", "supplier", "nation", "region"],
    10: ["customer", "orders", "lineitem", "nation"],
}
SPEC = importlib.util.spec_from_file_location(
    "stage8_inject", Path(__file__).with_name("stage8_inject.py"))
INJECT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INJECT)


def prelude(base, tables, mask, cache, workers):
    scan = ";".join(f"scan:{i + 1}={'gpu' if mask[i] else 'cpu'}"
                    for i in range(len(tables)))
    joins = ";".join("join:" + ",".join(str(k + 1) for k in range(i + 1)) +
                     f"={'gpu' if all(mask[:i + 1]) else 'cpu'}"
                     for i in range(1, len(tables)))
    return base + [
        f"SET pg_strom.device_map = '{scan + ';' + joins}'",
        f"SET pg_strom.join_order = '{','.join(str(i + 1) for i in range(len(tables)))}'",
        "SET pg_strom.pinned_inner_buffer_threshold = '0'",
        "SET enable_mergejoin = 'off'", "SET enable_nestloop = 'off'",
        f"SET pg_strom.enable_gpucache = '{'on' if cache else 'off'}'",
        f"SET max_parallel_workers_per_gather = {workers}",
    ]


def run_once(env, sql, prelude_stmts):
    doc = json.loads(run_psql(env, "tpch", prelude_stmts +
        [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=300).out)[0]
    return doc["Execution Time"]


def measure(env, sql, prelude_stmts):
    run_once(env, sql, prelude_stmts)
    return round(statistics.median([run_once(env, sql, prelude_stmts) for _ in range(3)]), 1)


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    params = json.loads((ROOT / "results/stage8/estimator.json").read_text())["params"]
    out = {"steps": 200, "lr": 1.0, "cases": []}
    for q, tables in TABLES.items():
        graph = QueryGraph(tables, {(i, i + 1): "k = k" for i in range(len(tables) - 1)})
        rows = {t: int(run_psql(env, "tpch", [f"SELECT count(*) FROM {t}"]).out.strip())
                for t in tables}
        widths = {}
        for t in tables:
            widths[t] = int(run_psql(env, "tpch",
                ["SELECT coalesce(max(avg_width), 16) FROM pg_stats "
                 f"WHERE tablename = '{t}'"]).out.strip() or 16)
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")

        t0 = time.monotonic()
        grad = search.gradient_device(graph, rows, widths, params,
                                      steps=out["steps"], lr=out["lr"])
        grad_ms = (time.monotonic() - t0) * 1000
        ref_cost, ref = search.enumerate_choice(graph, rows, widths, params)

        stmts = prelude(base, tables, grad["mask"], grad["cache"], grad["workers"])
        native = measure(env, sql, base)
        chosen = measure(env, sql, stmts)
        n0, h0, _ = result_digest(env, "tpch", sql, base)
        n1, h1, _ = result_digest(env, "tpch", sql, stmts)
        plan = json.loads(run_psql(env, "tpch", stmts +
            [f"EXPLAIN (FORMAT JSON) {sql}"], timeout_s=120).out)[0]["Plan"]
        verify = INJECT.verify(plan, {"order": tables,
                                      "devices": {t: ("gpu" if grad["mask"][i] else "cpu")
                                                  for i, t in enumerate(tables)},
                                      "workers": grad["workers"]}, graph)
        out["cases"].append({
            "query": q,
            "gradient": {"mask": grad["mask"], "cache": grad["cache"],
                         "workers": grad["workers"],
                         "discrete_cost": round(grad["discrete_cost"], 2),
                         "relaxed_cost": round(grad["relaxed_cost"], 2),
                         "gap": round(grad["gap"], 4),
                         "search_ms": round(grad_ms, 2)},
            "reference": {"cost": round(ref_cost, 2), "choice": ref,
                          "regret": round(grad["discrete_cost"] / ref_cost - 1, 4)},
            "native_ms": native, "chosen_ms": chosen,
            "delta_pct": round((chosen / native - 1) * 100, 2),
            "result_equal": h0 == h1 and n0 == n1,
            "plan_verified": verify,
        })
        print(json.dumps(out["cases"][-1], ensure_ascii=False), flush=True)
    (ROOT / "results/stage9/gradient_search.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
