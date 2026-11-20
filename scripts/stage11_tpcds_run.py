#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：TPC-DS 简单查询抽样执行。"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402
from ggqo.representation import QueryGraph  # noqa: E402

SRC = Path(__file__).resolve().parent.parent / "data" / "tpcds_queries"


def rewrite(sql: str) -> str:
    sql = re.sub(r"([+-])\s+([0-9]+)\s+days", r"\1 interval '\2 days'", sql, flags=re.I)
    return sql.strip().rstrip(";")


def parse(sql: str):
    body = sql
    m = re.split(r"\bwhere\b", body, maxsplit=1, flags=re.I)
    head, where = m[0], (m[1] if len(m) > 1 else "")
    fm = re.search(r"\bfrom\b(.*)", head, flags=re.I | re.S)
    if not fm:
        return [], []
    tables = []
    for item in fm.group(1).split(","):
        tm = re.match(r"\s*([a-z_][a-z0-9_]*)", item.strip(), re.I)
        if tm and tm.group(1).lower() not in ("where", "group", "order", "having", "limit"):
            tables.append(tm.group(1).lower())
    return tables, where


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    inv = json.loads((ROOT / "results/exp6_independent/tpcds_inventory.json").read_text())
    simple = [c["query"] for c in inv["cases"] if c["status"] == "simple"]
    colmap = {}
    def columns(table):
        if table not in colmap:
            res = run_psql(env, "tpcds", [
                "SELECT attname FROM pg_attribute WHERE attrelid = "
                f"'{table}'::regclass AND attnum > 0 AND NOT attisdropped"])
            for line in res.out.splitlines():
                if line.strip():
                    colmap.setdefault(line.strip(), set()).add(table)
        return
    out = {"cases": []}
    done = 0
    for name in simple:
        if done >= 31:
            break
        raw = (SRC / f"{name}.sql").read_text()
        sql = rewrite(raw)
        tables, where = parse(sql)
        if not tables:
            continue
        for t in tables:
            columns(t)
        edges = {}
        for a, b in re.findall(r"\b([a-z_][a-z0-9_]*)\s*=\s*([a-z_][a-z0-9_]*)\b", where, re.I):
            ta = colmap.get(a.lower())
            tb = colmap.get(b.lower())
            if ta and tb and len(ta) == 1 and len(tb) == 1 and ta != tb:
                ia, ib = tables.index(next(iter(ta))), tables.index(next(iter(tb)))
                if ia != ib:
                    edges.setdefault(tuple(sorted((ia, ib))), f"{a} = {b}")
        graph = QueryGraph(tables, edges)
        order, seen = [], set()
        cur = 0
        order.append(cur); seen.add(cur)
        while len(order) < len(tables):
            nxt = None
            for i in range(len(tables)):
                if i in seen:
                    continue
                if (min(i, order[-1]), max(i, order[-1])) in edges or any(
                        (min(i, j), max(i, j)) in edges for j in seen):
                    nxt = i
                    break
            if nxt is None:
                break
            order.append(nxt); seen.add(nxt)
        if len(order) != len(tables):
            continue
        try:
            run_psql(env, "tpcds", [f"EXPLAIN {sql}"], timeout_s=120)
        except Exception:
            continue
        try:
            doc = json.loads(run_psql(env, "tpcds", [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                                      timeout_s=600).out)[0]
            native = doc["Execution Time"]
        except Exception:
            continue
        n = len(tables)
        scan = ";".join(f"scan:{i + 1}=gpu" for i in range(n))
        joins = ";".join("join:" + ",".join(str(k + 1) for k in order[:i + 1]) + "=gpu"
                         for i in range(1, n))
        probes = []
        for fusion in (False, True):
            for preagg in (False, True):
                for pinned in ("0", "2MB"):
                    stmts = [f"SET pg_strom.device_map = '{scan + ';' + joins}'",
                             f"SET pg_strom.join_order = '{','.join(str(k + 1) for k in order)}'",
                             f"SET pg_strom.pinned_inner_buffer_threshold = '{pinned}'",
                             "SET pg_strom.enable_fusion = '%s'" % ("on" if fusion else "off"),
                             "SET pg_strom.enable_gpupreagg = '%s'" % ("on" if preagg else "off"),
                             "SET max_parallel_workers_per_gather = 0",
                             "SET statement_timeout='300s'"]
                    try:
                        r = run_psql(env, "tpcds", stmts +
                                     [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=600)
                        if r.rc != 0:
                            raise RuntimeError(r.err.strip()[:80])
                        d = json.loads(r.out)[0]
                        probes.append({"fusion": fusion, "preagg": preagg, "pinned": pinned,
                                       "ms": d["Execution Time"],
                                       "gpu": json.dumps(d["Plan"]).count("Gpu"),
                                       "stmts": stmts})
                    except Exception as exc:
                        probes.append({"fusion": fusion, "preagg": preagg,
                                       "pinned": pinned, "error": str(exc)[:80]})
        ok = [p for p in probes if p.get("ms") and p.get("gpu", 0) > 0]
        rec = {"query": name, "tables": tables, "order": [tables[i] for i in order],
               "native_ms": round(native, 1), "probes": len(probes), "gpu_probes": len(ok)}
        if ok:
            best = min(ok, key=lambda p: p["ms"])
            vals = [json.loads(run_psql(env, "tpcds", best["stmts"] +
                    [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=600).out)[0]["Execution Time"]
                    for _ in range(3)]
            warm = round(statistics.median(vals), 1)
            n0, h0, _ = result_digest(env, "tpcds", sql, ["SET statement_timeout='300s'"])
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
        done += 1
    (ROOT / "results/exp6_independent/tpcds_run.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
