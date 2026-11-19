#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 5：适配层等价性校验（恒等写入、CPU 等价、段和自检）。"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

SQL = Path("/home/xsy/GGQO/tpchgen/queries/tpch-06.sql").read_text(encoding="utf-8")
LOG = Path("/home/xsy/pg.log")


def plan_of(env, prelude):
    res = run_psql(env, "tpch", prelude + [f"EXPLAIN (COSTS, FORMAT JSON) {SQL}"])
    if res.rc != 0:
        return {"error": res.err.strip()[:120]}
    return json.loads(res.out)[0]["Plan"]


def find_preagg(plan):
    stack = [plan]
    while stack:
        node = stack.pop()
        if node.get("Custom Plan Provider") == "GpuPreAgg":
            return {"startup": node.get("Startup Cost"), "total": node.get("Total Cost")}
        stack.extend(node.get("Plans", []))
    return None


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuned = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = ["SET max_parallel_workers_per_gather = 0"] + [
        f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()]

    baseline = plan_of(env, base)
    preagg = find_preagg(baseline)
    identity = plan_of(env, base + [
        f"SET pg_strom.cost_override = 'preagg:1={preagg['startup']},{preagg['total']}'"])
    cpu_plan = plan_of(env, ["SET pg_strom.enabled = off"] + base)
    cpu_total = cpu_plan.get("Total Cost")
    cpu_equiv = plan_of(env, base + [
        f"SET pg_strom.cost_override = 'preagg:1=0,{cpu_total}'"])

    with LOG.open("rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        fh.seek(max(0, size - 200000))
        tail = fh.read().decode(errors="ignore").splitlines()
    lines = [l for l in tail if "GGQO_COSTCHECK preagg" in l][-4:]
    checks = []
    for line in lines:
        m = re.search(r'sum=([0-9.]+) total=([0-9.]+)', line)
        if m:
            s, t = float(m.group(1)), float(m.group(2))
            checks.append({"sum": s, "total": t, "diff": round(abs(s - t), 6)})

    out = {
        "baseline_root": baseline.get("Total Cost"),
        "baseline_preagg": preagg,
        "identity_root": identity.get("Total Cost"),
        "identity_delta": round(abs(identity.get("Total Cost", 0) - baseline.get("Total Cost", 0)), 6),
        "cpu_root": cpu_total,
        "cpu_equivalent_root": cpu_equiv.get("Total Cost"),
        "cpu_equivalent_delta": round(abs(cpu_equiv.get("Total Cost", 0) - cpu_total), 6)
        if cpu_total else None,
        "segment_checks": checks,
        "max_segment_diff": max((c["diff"] for c in checks), default=None),
        "cardinality_guc": "pg_strom.cardinality_override",
    }
    p = ROOT / "results" / "stage5" / "cost_equivalence.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
