#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：TPC-DS 简单查询解析诊断。"""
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


def rewrite(sql):
    return re.sub(r"([+-])\s+([0-9]+)\s+days", r"\1 interval '\2 days'", sql,
                  flags=re.I).strip().rstrip(";")


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    inv = json.loads((ROOT / "results/exp6_independent/tpcds_inventory.json").read_text())
    simple = [c["query"] for c in inv["cases"] if c["status"] == "simple"]
    colmap = {}
    def cols(t):
        if t not in colmap:
            res = run_psql(env, "tpcds", [
                "SELECT attname FROM pg_attribute WHERE attrelid = "
                f"'{t}'::regclass AND attnum > 0 AND NOT attisdropped"])
            colmap[t] = set(x.strip() for x in res.out.splitlines() if x.strip())
    out = []
    for name in simple:
        sql = rewrite((SRC / f"{name}.sql").read_text())
        head = re.split(r"\bwhere\b", sql, maxsplit=1, flags=re.I)[0]
        m = re.search(r"\bfrom\b(.*)", head, flags=re.I | re.S)
        tables = []
        if m:
            for item in m.group(1).split(","):
                tm = re.match(r"\s*([a-z_][a-z0-9_]*)", item.strip(), re.I)
                if tm and tm.group(1).lower() not in ("where", "group", "order", "having", "limit"):
                    tables.append(tm.group(1).lower())
        try:
            run_psql(env, "tpcds", [f"EXPLAIN {sql}"], timeout_s=120)
            explain = True
        except Exception:
            explain = False
        out.append({"query": name, "tables": tables, "explain": explain})
    print(json.dumps(out, ensure_ascii=False))
    (ROOT / "results/exp6_independent/tpcds_diag.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
