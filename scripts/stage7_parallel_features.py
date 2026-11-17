#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 7：并行度决策的特征规则与留一验证。"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo2.config import load_env  # noqa: E402
from ggqo2.db import run_psql  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
GAIN_TH = 0.05


def query_file(q: int) -> Path | None:
    for name in (f"tpch-{q}.sql", f"tpch-{q:02d}.sql"):
        p = QUERY_DIR / name
        if p.exists():
            return p
    return None


JOIN_TYPES = {"Hash Join", "Merge Join", "Nested Loop"}


def features(plan: dict) -> dict:
    total = plan.get("Total Cost") or 1.0
    f = {"total_cost": total, "n_rels": 0, "n_joins": 0, "gpu_nodes": 0,
         "gpu_cost": 0.0, "gather": 0, "max_rel_rows": 0, "plan_rows": plan.get("Plan Rows", 0)}

    def walk(node):
        nt = str(node.get("Node Type", ""))
        if node.get("Relation Name"):
            f["n_rels"] += 1
            f["max_rel_rows"] = max(f["max_rel_rows"], node.get("Plan Rows", 0))
        if nt in JOIN_TYPES or "GPU Join Quals" in node:
            f["n_joins"] += 1
        if nt.startswith("Gather"):
            f["gather"] = 1
        if "GPU" in " ".join(k for k in node if isinstance(k, str)):
            f["gpu_nodes"] += 1
            f["gpu_cost"] += node.get("Total Cost", 0.0)
        for ch in node.get("Plans", []):
            walk(ch)

    walk(plan)
    f["gpu_share"] = min(1.0, f["gpu_cost"] / total)
    f["has_gpu"] = 1 if f["gpu_nodes"] else 0
    return f


def explain_plan(env, sql: str, prelude: list[str], workers: int) -> dict:
    stmts = list(prelude) + [f"SET max_parallel_workers_per_gather = {workers}",
                             f"EXPLAIN (FORMAT JSON) {sql}"]
    res = run_psql(env, "tpch", stmts, timeout_s=180)
    if res.rc != 0:
        raise RuntimeError(res.err[:160])
    return json.loads(res.out)[0]["Plan"]


def loo_rule(cases, rule):
    """rule(case)->bool；返回留一准确率。"""
    correct = 0
    for i, c in enumerate(cases):
        train = [x for j, x in enumerate(cases) if j != i]
        pred = rule(c)
        correct += int(pred == (c["actual_gain"] >= GAIN_TH))
    return correct / len(cases)


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    prev = json.loads((ROOT / "results/stage7/parallel_rule.json").read_text())["cases"]
    timing = {c["query"]: c for c in prev if not c.get("skipped")}

    cases = []
    for q, t in timing.items():
        f = query_file(int(q))
        if not f:
            continue
        sql = f.read_text().strip().rstrip(";")
        serial_plan = explain_plan(env, sql, base, 0)
        par_plan = explain_plan(env, sql, base, 2)
        fs = features(serial_plan)
        fp = features(par_plan)
        cases.append({"query": int(q),
                      "serial_ms": t["serial_ms"],
                      "parallel_ms": t["parallel_ms"],
                      "actual_gain": t["actual_gain"],
                      "serial": fs,
                      "parallel": fp})

    numeric = ["total_cost", "n_rels", "n_joins", "gpu_share", "gather", "max_rel_rows"]
    # 单特征阈值规则
    best_single = None
    for feat in numeric:
        vals = sorted({round(c["serial"][feat], 4) for c in cases})
        ths = [(a + b) / 2 for a, b in zip(vals, vals[1:])] or vals
        for th in ths:
            for op in (">=", "<="):
                rule = (lambda c, f=feat, t=th, o=op:
                        (c["serial"][f] >= t) if o == ">=" else (c["serial"][f] <= t))
                acc = loo_rule(cases, rule)
                hit = sum(1 for c in cases if rule(c))
                cand = (acc, hit, feat, op, th)
                if best_single is None or cand > best_single:
                    best_single = cand

    # 双特征合取规则
    best_pair = None
    for f1, f2 in itertools.combinations(numeric, 2):
        v1 = sorted({round(c["serial"][f1], 4) for c in cases})
        v2 = sorted({round(c["serial"][f2], 4) for c in cases})
        t1s = [(a + b) / 2 for a, b in zip(v1, v1[1:])] or v1
        t2s = [(a + b) / 2 for a, b in zip(v2, v2[1:])] or v2
        for t1 in t1s:
            for t2 in t2s:
                rule = lambda c, a=f1, b=f2, x=t1, y=t2: (c["serial"][a] >= x and c["serial"][b] >= y)
                acc = loo_rule(cases, rule)
                hit = sum(1 for c in cases if rule(c))
                cand = (acc, hit, f1, t1, f2, t2)
                if best_pair is None or cand > best_pair:
                    best_pair = cand

    serial_all = sum(c["serial_ms"] for c in cases)
    par_all = sum(c["parallel_ms"] for c in cases)
    feat, op, th = best_single[2], best_single[3], best_single[4]

    def decide(c):
        v = c["serial"][feat]
        return v >= th if op == ">=" else v <= th

    sel = [c for c in cases if decide(c)]
    rule_ms = sum(c["parallel_ms"] if decide(c) else c["serial_ms"] for c in cases)
    tp = sum(1 for c in cases if decide(c) and c["actual_gain"] >= GAIN_TH)
    fp = sum(1 for c in cases if decide(c) and c["actual_gain"] < GAIN_TH)
    tn = sum(1 for c in cases if not decide(c) and c["actual_gain"] < GAIN_TH)
    fn = sum(1 for c in cases if not decide(c) and c["actual_gain"] >= GAIN_TH)
    out = {
        "n_cases": len(cases),
        "gain_threshold": GAIN_TH,
        "best_single": {"acc": round(best_single[0], 3), "hits": best_single[1],
                        "feature": feat, "op": op, "threshold": th},
        "best_pair": {"acc": round(best_pair[0], 3), "hits": best_pair[1],
                      "f1": best_pair[2], "t1": best_pair[3],
                      "f2": best_pair[4], "t2": best_pair[5]},
        "selected_queries": [c["query"] for c in sel],
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "always_serial_ms": round(serial_all, 1),
        "always_parallel_ms": round(par_all, 1),
        "rule_ms": round(rule_ms, 1),
        "rule_vs_serial_pct": round((rule_ms / serial_all - 1) * 100, 2),
        "rule_vs_parallel_pct": round((rule_ms / par_all - 1) * 100, 2),
        "cases": cases,
    }
    print(json.dumps({k: out[k] for k in out if k != "cases"}, ensure_ascii=False, indent=1))
    p = ROOT / "results/stage7"
    p.mkdir(parents=True, exist_ok=True)
    (p / "parallel_features.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                             encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
