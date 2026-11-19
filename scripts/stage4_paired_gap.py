#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 4 补充：结构档间隙的随机交错配对测量。

对每条查询比较原生与三种强制顺序（forward/reversed/rotated），
每臂五次、顺序随机交错，取中位；间隙 = 1 - 最快顺序中位 / 原生中位。
单卡开源模式，与阶段 4 原记录同环境。
结果：results/stage4/paired_gap.json
"""
from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env
from ggqo.db import result_digest, run_psql
from ggqo.plan import summarize

TPCH = Path("/home/xsy/GGQO/tpchgen/queries")
TARGETS = [("tpch_q5", 5, 6), ("tpch_q7", 7, 5), ("tpch_q8", 8, 7),
           ("tpch_q9", 9, 6), ("tpch_q10", 10, 4), ("tpch_q16", 16, 4)]
REPS = 5
SEED = 20261118


def run(env, sql, prelude):
    res = run_psql(env, "tpch", prelude + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                   timeout_s=120)
    if res.rc != 0:
        return {"error": (res.err.strip() or f"rc={res.rc}")[:120]}
    doc = json.loads(res.out)[0]
    plan = summarize(doc["Plan"])
    return {"ms": round(doc["Execution Time"], 1),
            "plan": plan["plan_sha256"][:12], "gpu": plan["gpu_nodes"],
            "workers": plan["workers_launched"]}


def main() -> int:
    env = load_env(ROOT / "configs/server.yaml")
    tuned = json.loads((ROOT / "results/exp1_structure_gap/tuning_summary.json").read_text())
    base = ["SET statement_timeout = '60s'",
            "SET pg_strom.join_order_penalty = 'off'"] + [
        f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()]
    out = {"protocol": {"reps_per_arm": REPS, "seed": SEED,
                        "order": "随机交错", "mode": "单卡开源",
                        "join_order_penalty": "off"},
           "cases": []}
    for qid, q, n in TARGETS:
        sql = (TPCH / f"tpch-{q:02d}.sql").read_text(encoding="utf-8").strip().rstrip(";")
        orders = {"forward": list(range(1, n + 1)),
                  "reversed": list(range(n, 0, -1)),
                  "rotated": list(range(2, n + 1)) + [1]}
        arms = {"native": base}
        for name, order in orders.items():
            arms[name] = base + ["SET pg_strom.join_order = '"
                                 + ",".join(map(str, order)) + "'"]
        run(env, sql, base)  # 预热
        sequence = [name for name in arms for _ in range(REPS)]
        random.Random(SEED + q).shuffle(sequence)
        runs = {name: [] for name in arms}
        errors = []
        for name in sequence:
            rec = run(env, sql, arms[name])
            if "ms" in rec:
                runs[name].append(rec)
            else:
                errors.append({"arm": name, "error": rec["error"]})
        medians = {name: (round(statistics.median(r["ms"] for r in rows), 1)
                          if rows else None)
                   for name, rows in runs.items()}
        candidates = {k: v for k, v in medians.items() if k != "native" and v}
        best = min(candidates, key=candidates.get) if candidates else None
        native_ms = medians["native"]
        gap = (round(1 - candidates[best] / native_ms, 4)
               if best and native_ms else None)
        equal = None
        if best:
            n0, h0, _ = result_digest(env, "tpch", sql, base)
            n1, h1, _ = result_digest(env, "tpch", sql, arms[best])
            equal = (n0 == n1 and h0 == h1)
        rec = {"query": qid, "relations": n, "sequence": sequence,
               "medians": medians, "best_order": best,
               "best_ms": candidates.get(best) if best else None,
               "native_ms": native_ms, "gap": gap,
               "amplification": (round(max(medians[k] for k in candidates)
                                       / min(medians[k] for k in candidates), 3)
                                 if len(candidates) >= 2 else None),
               "result_equal": equal,
               "runs": {k: [r["ms"] for r in v] for k, v in runs.items()},
               "plans": {k: (v[0]["plan"] if v else None) for k, v in runs.items()},
               "errors": errors}
        out["cases"].append(rec)
        print(json.dumps({k: rec[k] for k in
                          ("query", "medians", "best_order", "gap",
                           "amplification", "result_equal", "errors")},
                         ensure_ascii=False), flush=True)
    (ROOT / "results/exp1_structure_gap").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/exp1_structure_gap/paired_gap.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
