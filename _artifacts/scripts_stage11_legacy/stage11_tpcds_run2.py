#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：TPC-DS 重复表名查询补齐。"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo2.config import load_env  # noqa: E402
from ggqo2.db import result_digest, run_psql  # noqa: E402
from ggqo2.representation import QueryGraph  # noqa: E402

SRC = Path("/tmp/tpcds_queries")
FAILED = ["query17", "query18", "query25", "query29", "query3", "query36",
          "query42", "query50", "query52", "query85", "query86", "query96"]


def rewrite(sql):
    return re.sub(r"([+-])\s+([0-9]+)\s+days", r"\1 interval '\2 days'", sql,
                  flags=re.I).strip().rstrip(";")


def parse(sql):
    head = re.split(r"\bwhere\b", sql, maxsplit=1, flags=re.I)[0]
    where = re.split(r"\bwhere\b", sql, maxsplit=1, flags=re.I)[1] if "where" in sql.lower() else ""
    m = re.search(r"\bfrom\b(.*)", head, flags=re.I | re.S)
    occ = []
    if m:
        for item in m.group(1).split(","):
            tm = re.match(r"\s*([a-z_][a-z0-9_]*)(?:\s+(?:as\s+)?([a-z_][a-z0-9_]*))?", item.strip(), re.I)
            if not tm:
                continue
            t = tm.group(1).lower()
            if t in ("where", "group", "order", "having", "limit"):
                continue
            a = (tm.group(2) or t).lower()
            occ.append((t, a))
    return occ, where


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    out = {"cases": []}
    for name in FAILED:
        sql = rewrite((SRC / f"{name}.sql").read_text())
        occ, where = parse(sql)
        if not occ:
            continue
        labels = [a for _t, a in occ]
        amap = {a: i for i, (_t, a) in enumerate(occ)}
        cols = {}
        for i, (t, _a) in enumerate(occ):
            res = run_psql(env, "tpcds", [
                "SELECT attname FROM pg_attribute WHERE attrelid = "
                f"'{t}'::regclass AND attnum > 0 AND NOT attisdropped"])
            for c in res.out.splitlines():
                if c.strip():
                    cols.setdefault(c.strip(), []).append(i)
        edges = {}
        for a, _ca, b, _cb in re.findall(
                r"\b([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)\s*=\s*"
                r"([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)\b", where, re.I):
            ia, ib = amap.get(a.lower()), amap.get(b.lower())
            if ia is not None and ib is not None and ia != ib:
                edges.setdefault(tuple(sorted((ia, ib))), f"{a}.{_ca} = {b}.{_cb}")
        for a, _ca, b in re.findall(
                r"\b([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)\s*=\s*([a-z_][a-z0-9_]*)\b",
                where, re.I):
            ia = amap.get(a.lower())
            cb = cols.get(b.lower(), [])
            ib = cb[0] if len(cb) == 1 else None
            if ia is not None and ib is not None and ia != ib:
                edges.setdefault(tuple(sorted((ia, ib))), f"{a}.{_ca} = {b}")
        for b, _cb, a in re.findall(
                r"\b([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)\s*=\s*([a-z_][a-z0-9_]*)\b",
                where, re.I):
            ia = amap.get(a.lower())
            cb = cols.get(b.lower(), [])
            ib = cb[0] if len(cb) == 1 else None
            if ia is not None and ib is not None and ia != ib:
                edges.setdefault(tuple(sorted((ia, ib))), f"{a} = {b}.{_cb}")
        for a, b in re.findall(r"\b([a-z_][a-z0-9_]*)\s*=\s*([a-z_][a-z0-9_]*)\b", where, re.I):
            ca, cb = cols.get(a.lower(), []), cols.get(b.lower(), [])
            if len(ca) == 1 and len(cb) == 1 and ca[0] != cb[0]:
                edges.setdefault(tuple(sorted((ca[0], cb[0]))), f"{a} = {b}")
        graph = QueryGraph(labels, edges)
        rows = {}
        widths = {}
        for t, a in occ:
            rows[a] = int(run_psql(env, "tpcds", [f"SELECT count(*) FROM {t}"]).out.strip())
            widths[a] = int(run_psql(env, "tpcds", [
                "SELECT coalesce(max(avg_width),16) FROM pg_stats "
                f"WHERE tablename='{t}'"]).out.strip() or 16)
        order, seen = [0], {0}
        while len(order) < len(labels):
            nxt = None
            for i in range(len(labels)):
                if i in seen:
                    continue
                if any((min(i, j), max(i, j)) in edges for j in seen):
                    nxt = i
                    break
            if nxt is None:
                break
            order.append(nxt)
            seen.add(nxt)
        if len(order) != len(labels):
            out["cases"].append({"query": name, "error": "no-order"})
            continue
        try:
            native = json.loads(run_psql(env, "tpcds", [
                f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=600).out)[0]["Execution Time"]
        except Exception as exc:
            out["cases"].append({"query": name, "error": str(exc)[:80]})
            continue
        n = len(labels)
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
                        probes.append({"fusion": fusion, "preagg": preagg,
                                       "pinned": pinned, "ms": d["Execution Time"],
                                       "gpu": json.dumps(d["Plan"]).count("Gpu"),
                                       "stmts": stmts})
                    except Exception as exc:
                        probes.append({"fusion": fusion, "preagg": preagg,
                                       "pinned": pinned, "error": str(exc)[:80]})
        ok = [p for p in probes if p.get("ms") and p.get("gpu", 0) > 0]
        rec = {"query": name, "tables": [t for t, _ in occ], "order": [labels[i] for i in order],
               "native_ms": round(native, 1), "gpu_probes": len(ok)}
        if ok:
            best = min(ok, key=lambda p: p["ms"])
            vals = [json.loads(run_psql(env, "tpcds", best["stmts"] +
                    [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=600).out)[0]["Execution Time"]
                    for _ in range(3)]
            warm = round(statistics.median(vals), 1)
            n0, h0, _ = result_digest(env, "tpcds", sql, ["SET statement_timeout='300s'"])
            n1, h1, _ = result_digest(env, "tpcds", sql, best["stmts"])
            rec.update({"best": {k: best[k] for k in ("fusion", "preagg", "pinned")},
                        "best_ms": warm, "delta_pct": round((warm / native - 1) * 100, 2),
                        "fallback": warm > native,
                        "result_equal": h0 == h1 and n0 == n1})
        out["cases"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    (ROOT / "results/stage11/tpcds_run2.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
