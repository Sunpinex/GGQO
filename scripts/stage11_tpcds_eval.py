#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：TPC-DS 简单查询端到端抽样。"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo2 import search  # noqa: E402
from ggqo2.config import load_env  # noqa: E402
from ggqo2.db import result_digest, run_psql  # noqa: E402
from ggqo2.representation import QueryGraph  # noqa: E402

SRC = Path("/tmp/tpcds_queries")


def parse(sql: str):
    body = sql.strip().rstrip(";")
    m = re.split(r"\bwhere\b", body, maxsplit=1, flags=re.I)
    head, where = m[0], (m[1] if len(m) > 1 else "")
    fm = re.search(r"\bfrom\b(.*)", head, flags=re.I | re.S)
    if not fm:
        return [], {}
    tables, aliases = [], {}
    for item in fm.group(1).split(","):
        tm = re.match(r"\s*([a-z_][a-z0-9_]*)\s+(?:as\s+)?([a-z_][a-z0-9_]*)", item, re.I)
        if not tm:
            continue
        t, a = tm.group(1).lower(), tm.group(2).lower()
        if t in ("where", "group", "order", "having", "limit"):
            continue
        aliases[a] = len(tables)
        aliases[t] = len(tables)
        tables.append(t)
    preds = {}
    for a, ca, b, cb in re.findall(
            r"([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)\s*=\s*([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)",
            where, re.I):
        ia, ib = aliases.get(a.lower()), aliases.get(b.lower())
        if ia is None or ib is None or ia == ib:
            continue
        preds.setdefault(tuple(sorted((ia, ib))), f"{a}.{ca} = {b}.{cb}")
    return tables, preds


def prelude(tables, order, fusion, preagg, pinned):
    n = len(tables)
    scan = ";".join(f"scan:{i + 1}=gpu" for i in range(n))
    parts = [f"SET pg_strom.device_map = '{scan}'"]
    if n > 1:
        joins = ";".join("join:" + ",".join(str(k + 1) for k in order[:i + 1]) + "=gpu"
                         for i in range(1, n))
        parts.append(f"SET pg_strom.device_map = '{scan + ';' + joins}'")
        parts.append(f"SET pg_strom.join_order = "
                     f"'{','.join(str(k + 1) for k in order)}'")
    return ["SET statement_timeout='300s'"] + parts + [
        f"SET pg_strom.pinned_inner_buffer_threshold = '{pinned}'",
        "SET enable_mergejoin = 'off'", "SET enable_nestloop = 'off'",
        f"SET pg_strom.enable_fusion = '{'on' if fusion else 'off'}'",
        f"SET pg_strom.enable_gpupreagg = '{'on' if preagg else 'off'}'",
        "SET max_parallel_workers_per_gather = 0",
    ]


def run(env, sql, stmts):
    res = run_psql(env, "tpcds", stmts +
                   [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=600)
    if res.rc != 0:
        raise RuntimeError(res.err.strip()[:120])
    return json.loads(res.out)[0]["Execution Time"], json.loads(res.out)[0]["Plan"]


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    inv = json.loads((ROOT / "results/stage11/tpcds_inventory.json").read_text())
    simple = [c["query"] for c in inv["cases"] if c["status"] == "simple"]
    out = {"cases": []}
    for name in simple[:3]:
        sql = (SRC / f"{name}.sql").read_text()
        tables, preds = parse(sql)
        if not tables:
            out["cases"].append({"query": name, "error": "no-tables"})
            continue
        graph = QueryGraph(tables, preds)
        orders = search.enumerate_orders(graph)
        if not orders:
            out["cases"].append({"query": name, "tables": tables,
                                 "error": "no-legal-order"})
            continue
        order = sorted(orders, key=lambda o: -len(o))[0]
        base = ["SET statement_timeout='300s'"]
        native = []
        for _ in range(3):
            native.append(run(env, sql, base)[0])
        native = round(statistics.median(native), 1)
        n0, h0, _ = result_digest(env, "tpcds", sql, base)
        probes = []
        for fusion in (False, True):
            for preagg in (False, True):
                for pinned in ("0", "2MB"):
                    stmts = prelude(tables, order, fusion, preagg, pinned)
                    try:
                        ms, plan = run(env, sql, stmts)
                        probes.append({"fusion": fusion, "preagg": preagg,
                                       "pinned": pinned, "ms": round(ms, 1),
                                       "gpu": json.dumps(plan).count("Gpu"),
                                       "stmts": stmts})
                    except Exception as exc:
                        probes.append({"fusion": fusion, "preagg": preagg,
                                       "pinned": pinned, "error": str(exc)[:100]})
        ok = [p for p in probes if p.get("ms") and p.get("gpu", 0) > 0]
        rec = {"query": name, "tables": tables, "order": [tables[i] for i in order],
               "native_ms": native, "probes": len(probes), "gpu_probes": len(ok)}
        if ok:
            best = min(ok, key=lambda p: p["ms"])
            vals = [run(env, sql, best["stmts"])[0] for _ in range(3)]
            warm = round(statistics.median(vals), 1)
            n1, h1, _ = result_digest(env, "tpcds", sql, best["stmts"])
            rec.update({"best": {k: best[k] for k in ("fusion", "preagg", "pinned")},
                        "best_ms": warm,
                        "delta_pct": round((warm / native - 1) * 100, 2),
                        "fallback": warm > native,
                        "result_equal": h0 == h1 and n0 == n1})
        else:
            rec.update({"fallback": True, "reason": "no-gpu-plan"})
        out["cases"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    (ROOT / "results/stage11/tpcds_eval.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
