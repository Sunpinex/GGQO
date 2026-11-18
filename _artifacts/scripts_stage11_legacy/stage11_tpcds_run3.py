#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：剩余 12 条 TPC-DS 查询（仅设备与融合候选，不强制顺序）。"""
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

SRC = Path("/tmp/tpcds_queries")
FAILED = ["query17", "query18", "query25", "query29", "query3", "query36",
          "query42", "query50", "query52", "query85", "query86", "query96"]


def rewrite(sql):
    return re.sub(r"([+-])\s+([0-9]+)\s+days", r"\1 interval '\2 days'", sql,
                  flags=re.I).strip().rstrip(";")


def tables_of(sql):
    head = re.split(r"\bwhere\b", sql, maxsplit=1, flags=re.I)[0]
    m = re.search(r"\bfrom\b(.*)", head, flags=re.I | re.S)
    out = []
    if m:
        for item in m.group(1).split(","):
            tm = re.match(r"\s*([a-z_][a-z0-9_]*)", item.strip(), re.I)
            if tm and tm.group(1).lower() not in ("where", "group", "order", "having", "limit"):
                out.append(tm.group(1).lower())
    return out


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    out = {"cases": []}
    for name in FAILED:
        sql = rewrite((SRC / f"{name}.sql").read_text())
        tabs = tables_of(sql)
        scan = ";".join(f"scan:{i + 1}=gpu" for i in range(len(tabs)))
        base = ["SET statement_timeout='300s'"]
        try:
            native = statistics.median([
                json.loads(run_psql(env, "tpcds", base +
                    [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=600).out)[0]["Execution Time"]
                for _ in range(3)])
        except Exception as exc:
            out["cases"].append({"query": name, "error": str(exc)[:80]})
            continue
        probes = []
        for fusion in (False, True):
            for preagg in (False, True):
                for pinned in ("0", "2MB"):
                    stmts = [f"SET pg_strom.device_map = '{scan}'",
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
        rec = {"query": name, "tables": tabs, "native_ms": round(native, 1),
               "probes": len(probes), "gpu_probes": len(ok)}
        if ok:
            best = min(ok, key=lambda p: p["ms"])
            vals = [json.loads(run_psql(env, "tpcds", best["stmts"] +
                    [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=600).out)[0]["Execution Time"]
                    for _ in range(3)]
            warm = round(statistics.median(vals), 1)
            n0, h0, _ = result_digest(env, "tpcds", sql, base)
            n1, h1, _ = result_digest(env, "tpcds", sql, best["stmts"])
            rec.update({"best": {k: best[k] for k in ("fusion", "preagg", "pinned")},
                        "best_ms": warm, "delta_pct": round((warm / native - 1) * 100, 2),
                        "fallback": warm > native,
                        "result_equal": h0 == h1 and n0 == n1})
        else:
            rec.update({"fallback": True, "reason": "no-gpu-plan"})
        out["cases"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    (ROOT / "results/stage11/tpcds_run3.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
