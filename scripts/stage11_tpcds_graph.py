#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：用 sqlglot + 系统目录构建 TPC-DS 查询的连接图。

表来自 sqlglot 的 exp.Table；无表限定的连接列用 pg_attribute 反查所属表。
结果：results/stage11/tpcds_graphs.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import sqlglot
from sqlglot import exp

ROOT = Path("/home/xsy/GGQO/repo")
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

SRC = Path(__file__).resolve().parent.parent / "data" / "tpcds_queries"
NAMES = [f"query{i}" for i in range(1, 100)]


def column_owner(env, table, cache):
    if table in cache:
        return cache[table]
    res = run_psql(env, "tpcds", [
        "SELECT attname FROM pg_attribute WHERE attrelid = "
        f"'{table}'::regclass AND attnum > 0 AND NOT attisdropped"])
    cols = [line.strip() for line in res.out.splitlines() if line.strip()] if res.rc == 0 else []
    cache[table] = set(cols)
    return cache[table]


def build(env, sql, cache):
    tree = sqlglot.parse_one(sql, dialect="postgres")
    tables, alias = [], {}
    for t in tree.find_all(exp.Table):
        name = t.name.lower()
        if name and name not in tables:
            tables.append(name)
        a = (t.alias or "").lower()
        if a:
            alias[a] = name
        alias.setdefault(name, name)
    owners = {t: column_owner(env, t, cache) for t in tables}

    def owner_of(col):
        tab = (col.table or "").lower()
        if tab and tab in alias:
            return alias[tab]
        name = (col.name or "").lower()
        hits = [t for t in tables if name in owners[t]]
        return hits[0] if len(hits) == 1 else None

    preds = {}
    for eq in tree.find_all(exp.EQ):
        left, right = eq.left, eq.right
        if isinstance(left, exp.Column) and isinstance(right, exp.Column):
            lt, rt = owner_of(left), owner_of(right)
            if lt in tables and rt in tables and lt != rt:
                key = tuple(sorted((tables.index(lt), tables.index(rt))))
                preds.setdefault(key, f"{left.sql()} = {right.sql()}")
    return tables, preds


def main() -> int:
    env = load_env(ROOT / "configs/server.yaml")
    cache = {}
    out = {"graphs": {}}
    for name in NAMES:
        path = SRC / f"{name}.sql"
        if not path.exists():
            out["graphs"][name] = {"error": "missing"}
            continue
        try:
            tables, preds = build(env, path.read_text(), cache)
        except Exception as exc:
            out["graphs"][name] = {"error": str(exc)[:120]}
            continue
        out["graphs"][name] = {"tables": tables,
                               "preds": {f"{k[0]},{k[1]}": v for k, v in preds.items()}}
        print(name, len(tables), "preds", len(preds), flush=True)
    (ROOT / "results/exp6_independent/tpcds_graphs.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
