#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 10：JOB 开发子图端到端验证（阶段 9 系统）。"""
from __future__ import annotations

import importlib.util
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo import search  # noqa: E402
from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402
from ggqo.labels import plan_pinned  # noqa: E402
from ggqo.representation import QueryGraph  # noqa: E402

JOB_DIR = Path("/home/xsy/GGQO/job/queries")
SPEC = importlib.util.spec_from_file_location(
    "stage8_inject", Path(__file__).with_name("stage8_inject.py"))
INJECT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INJECT)


def parse(sql: str):
    body = sql.strip().rstrip(";")
    m = re.split(r"\bWHERE\b", body, maxsplit=1, flags=re.IGNORECASE)
    head = m[0]
    where = m[1] if len(m) > 1 else ""
    fm = re.search(r"\bFROM\b(.*)", head, flags=re.IGNORECASE | re.DOTALL)
    from_part = fm.group(1)
    items = [x.strip() for x in from_part.split(",") if x.strip()]
    tables, aliases = [], {}
    for item in items:
        tm = re.match(r"([a-z_][a-z0-9_]*)\s+(?:AS\s+)?([a-z_][a-z0-9_]*)", item, re.I)
        if not tm:
            continue
        table, alias = tm.group(1).lower(), tm.group(2).lower()
        aliases[alias] = len(tables)
        aliases[table] = len(tables)
        tables.append(table)
    preds = {}
    for a, ca, b, cb in re.findall(
            r"([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)\s*=\s*([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)",
            where, re.I):
        ia, ib = aliases.get(a.lower()), aliases.get(b.lower())
        if ia is None or ib is None or ia == ib:
            continue
        preds.setdefault(tuple(sorted((ia, ib))), f"{a}.{ca} = {b}.{cb}")
    return tables, preds


def prelude(base, tables, order, fusion_flag, preagg, pinned):
    n = len(tables)
    scan = ";".join(f"scan:{i + 1}=gpu" for i in range(n))
    joins = ";".join("join:" + ",".join(str(k + 1) for k in order[:i + 1]) + "=gpu"
                     for i in range(1, n))
    return base + [
        f"SET pg_strom.device_map = '{scan + ';' + joins}'",
        f"SET pg_strom.join_order = '{','.join(str(i + 1) for i in order)}'",
        "SET pg_strom.pinned_inner_buffer_threshold = '%s'" % pinned,
        "SET enable_mergejoin = 'off'", "SET enable_nestloop = 'off'",
        "SET pg_strom.enable_gpucache = 'on'",
        "SET pg_strom.enable_fusion = '%s'" % ("on" if fusion_flag else "off"),
        "SET pg_strom.enable_gpupreagg = '%s'" % ("on" if preagg else "off"),
        "SET max_parallel_workers_per_gather = 0",
    ]


def run_once(env, sql, stmts):
    res = run_psql(env, "job", stmts +
                   [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=600)
    if res.rc != 0:
        raise RuntimeError(res.err.strip()[:120])
    doc = json.loads(res.out)[0]
    return doc["Execution Time"], doc["Plan"]


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/exp1_structure_gap/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    out = {"db": "job", "cases": []}
    for qid in ("001", "002", "003"):
        sql = (JOB_DIR / f"job-{qid}.sql").read_text().strip().rstrip(";")
        tables, preds = parse(sql)
        graph = QueryGraph(tables, preds)
        orders = search.enumerate_orders(graph)
        if not orders:
            out["cases"].append({"query": qid, "error": "no-legal-order"})
            continue
        order = sorted(orders, key=lambda o: -len(o))[0]
        native = []
        for _ in range(3):
            ms, _ = run_once(env, sql, base)
            native.append(ms)
        native_warm = round(statistics.median(native), 1)
        n0, h0, _ = result_digest(env, "job", sql, base)
        probes = []
        for fusion_flag in (False, True):
            for preagg in (False, True):
                for pinned in ("0", "2MB"):
                    stmts = prelude(base, tables, order, fusion_flag, preagg, pinned)
                    try:
                        ms, plan = run_once(env, sql, stmts)
                        verify = INJECT.verify(plan, {
                            "order": [tables[i] for i in order],
                            "devices": {t: "gpu" for t in tables},
                            "workers": 0}, graph)
                        gpu_nodes = json.dumps(plan).count("Gpu")
                        probes.append({"fusion": fusion_flag, "preagg": preagg,
                                       "pinned": pinned, "ms": round(ms, 1),
                                       "matched": verify["matched"],
                                       "gpu_nodes": gpu_nodes, "stmts": stmts,
                                       "plan_pinned": plan_pinned(plan)})
                    except Exception as exc:
                        probes.append({"fusion": fusion_flag, "preagg": preagg,
                                       "pinned": pinned, "error": str(exc)[:120]})
        ok = [p for p in probes if p.get("matched") and p.get("ms")]
        rec = {"query": qid, "tables": tables, "order": [tables[i] for i in order],
               "native_ms": native_warm, "probes": len(probes),
               "verified": len(ok),
               "max_gpu_nodes": max((p.get("gpu_nodes", 0) for p in probes), default=0)}
        if not ok:
            rec.update({"fallback": True, "reason": "no-verified"})
        else:
            best = min(ok, key=lambda p: p["ms"])
            vals = []
            for _ in range(3):
                ms, _ = run_once(env, sql, best["stmts"])
                vals.append(ms)
            warm = round(statistics.median(vals), 1)
            n1, h1, _ = result_digest(env, "job", sql, best["stmts"])
            fallback = warm > native_warm
            rec.update({"best": {k: best[k] for k in ("fusion", "preagg", "pinned")},
                        "validated_ms": warm, "fallback": fallback,
                        "delta_pct": 0.0 if fallback else round((warm / native_warm - 1) * 100, 2),
                        "result_equal": h0 == h1 and n0 == n1})
        out["cases"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    (ROOT / "results/exp5_direction/job_eval.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
