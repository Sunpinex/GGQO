#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 3：软惩罚模式抽查（模式①，代价竞争）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import explain_json  # noqa: E402
from ggqo.plan import node_records, summarize  # noqa: E402

SQL = ("SELECT count(*) AS n FROM lineitem JOIN orders ON l_orderkey = o_orderkey "
       "WHERE o_orderdate < DATE '1995-03-15'")


def run(env, prelude):
    doc, _ = explain_json(env, "tpch", SQL, ["SET statement_timeout = '120s'"] + prelude)
    root = doc["Plan"]
    s = summarize(root)
    nodes = node_records(root)
    rel1 = sorted({n["device"] for n in nodes if n["relation"] == "lineitem"})
    return {"gpu": s["gpu_nodes"], "rel1": ",".join(rel1) or "none",
            "cost": root.get("Total Cost"), "plan": s["plan_sha256"][:12]}


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    native = run(env, [])
    soft = run(env, ["SET pg_strom.device_penalty = on",
                     "SET pg_strom.device_map = 'scan:1=cpu'"])
    noop = run(env, ["SET pg_strom.device_penalty = on",
                     "SET pg_strom.device_map = 'scan:1=gpu'"])
    print("native:", native)
    print("soft_cpu:", soft)
    print("soft_gpu_noop:", noop)
    print("soft changed:", soft["plan"] != native["plan"], "cost_ok:", (soft["cost"] or 0) < 1e9)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
