#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：TPC-DS 99 条计划级 GPU 清点（不执行）。"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

SRC = Path(__file__).resolve().parent.parent / "data" / "tpcds_queries"


def tables_of(sql: str) -> list[str]:
    head = re.split(r"\bwhere\b", sql, maxsplit=1, flags=re.I)[0]
    m = re.search(r"\bfrom\b(.*)", head, flags=re.I | re.S)
    if not m:
        return []
    out = []
    for item in m.group(1).split(","):
        tm = re.match(r"\s*([a-z_][a-z0-9_]*)", item.strip(), re.I)
        if tm and tm.group(1).lower() not in ("where", "group", "order", "having", "limit"):
            out.append(tm.group(1).lower())
    return out


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    files = sorted(SRC.glob("query*.sql"))
    out = {"total": len(files), "cases": [], "summary": {}}
    gpu = 0
    for f in files:
        sql = f.read_text().strip().rstrip(";")
        tabs = tables_of(sql)
        scan = ";".join(f"scan:{i + 1}=gpu" for i in range(len(tabs)))
        stmts = [f"SET pg_strom.device_map = '{scan}'", "SET statement_timeout='120s'"]
        res = run_psql(env, "tpcds", stmts + [f"EXPLAIN (FORMAT JSON) {sql}"], timeout_s=300)
        ok = res.rc == 0
        g = json.dumps(res.out).count("Gpu") if ok else 0
        gpu += 1 if g > 0 else 0
        out["cases"].append({"query": f.stem, "tables": len(tabs),
                             "gpu_mentions": g, "ok": ok})
    out["summary"] = {"queries": len(files), "gpu_plan_queries": gpu,
                      "non_gpu": len(files) - gpu}
    print(json.dumps(out["summary"], ensure_ascii=False))
    p = ROOT / "results/exp6_independent"
    p.mkdir(parents=True, exist_ok=True)
    (p / "tpcds_plans.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
