#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：检查 JSON 计划中的缓冲字段名。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("/home/xsy/GGQO/repo")
sys.path.insert(0, str(ROOT / "src"))

from ggqo2.config import load_env  # noqa: E402
from ggqo2.db import run_psql  # noqa: E402
from ggqo2.plan import walk  # noqa: E402

env = load_env(ROOT / "configs" / "server.yaml")
sql = "SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey = o.o_orderkey"
res = run_psql(env, "tpch", ["SET pg_strom.force_device = 'gpu'",
                            "SET max_parallel_workers_per_gather = 0",
                            "SET pg_strom.explain_developer_mode = on",
                            "SET pg_strom.join_order = '1,2'",
                            f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"])
doc = json.loads(res.out)[0]
for nid, node in walk(doc["Plan"]):
    keys = [k for k in node if "uffer" in k or "puJoin" in k]
    if keys:
        print(nid, node.get("Custom Plan Provider"), {k: node[k] for k in keys})
