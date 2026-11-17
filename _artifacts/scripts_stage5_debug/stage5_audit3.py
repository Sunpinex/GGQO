#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 5：复核 v3 标签（摘要、融合映射、Pinned）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("/home/xsy/GGQO/repo")
sys.path.insert(0, str(ROOT / "src"))

from ggqo2.config import load_env  # noqa: E402
from ggqo2.db import result_digest  # noqa: E402

LABELS = ROOT / "results" / "stage5" / "labels_full_v3.jsonl"
TPCH = Path("/home/xsy/GGQO/tpchgen/queries")
rows = [json.loads(l) for l in LABELS.read_text().splitlines() if l.strip()]
print("records:", len(rows))
print("fusion_map non-empty:", sum(1 for r in rows if r.get("fusion_map")))
print("pinned records:", [(r["query"], r["status"], r["exec_ms"], r.get("pinned_used"))
                          for r in rows if r["config"] == "pinned"])

env = load_env(ROOT / "configs" / "server.yaml")
tuned = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
base = ["SET statement_timeout = '60s'", "SET pg_strom.explain_developer_mode = on"] + [
    f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()]
sql = (TPCH / "tpch-05.sql").read_text()
n, digest, _ = result_digest(env, "tpch", sql, base)
stored = next(r for r in rows if r["query"] == "tpch_q5" and r["config"] == "native")
print("stored:", stored["result_hash"], "recomputed:", digest, "equal:", digest == stored["result_hash"])
