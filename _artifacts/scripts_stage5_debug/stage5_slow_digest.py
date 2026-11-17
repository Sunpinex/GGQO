#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 5：慢顺序配置的结果一致性抽查。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path("/home/xsy/GGQO/repo")
sys.path.insert(0, str(ROOT / "src"))

from ggqo2.config import load_env  # noqa: E402
from ggqo2.db import result_digest  # noqa: E402

env = load_env(ROOT / "configs" / "server.yaml")
tuned = (ROOT / "results/stage4/tuning_summary.json").read_text()
import json  # noqa: E402
base = [f"SET {k} = {v}" for k, v in
        json.loads(tuned)["configs"][json.loads(tuned)["best_config"]].items()]
sql = Path("/home/xsy/GGQO/tpchgen/queries/tpch-05.sql").read_text()
n0, h0, _ = result_digest(env, "tpch", sql, base)
for order in ("1,2,3,4,5,6", "2,3,4,5,6,1"):
    n, h, _ = result_digest(env, "tpch", sql, base + [f"SET pg_strom.join_order = '{order}'"])
    print(order, "n", n, "equal", h == h0)
