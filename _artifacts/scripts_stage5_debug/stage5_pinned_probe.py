#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 5：用低阈值触发 Pinned 路径。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("/home/xsy/GGQO/repo")
sys.path.insert(0, str(ROOT / "src"))

from ggqo2.config import load_env  # noqa: E402
from ggqo2.db import run_psql  # noqa: E402

TPCH = Path("/home/xsy/GGQO/tpchgen/queries")
env = load_env(ROOT / "configs" / "server.yaml")
tuned = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
base = ["SET statement_timeout = '60s'"] + [
    f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()]

for num in (5, 9, 10):
    sql = (TPCH / f"tpch-{num:02d}.sql").read_text()
    for label, prelude in (("native", []),
                           ("pinned_1mb", ["SET pg_strom.pinned_inner_buffer_threshold = '1MB'"])):
        res = run_psql(env, "tpch", base + prelude +
                       [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=120)
        if res.rc != 0:
            print(f"q{num}", label, "ERROR", res.err[:80])
            continue
        doc = json.loads(res.out)[0]
        plan = doc["Plan"]
        keys = []

        def walk(node):
            keys.extend([k for k in node if "pinned" in str(k).lower()])
            for child in node.get("Plans") or []:
                walk(child)
        walk(plan)
        print(f"q{num}", label, "ms", doc.get("Execution Time"), "pinned keys", keys[:4])
