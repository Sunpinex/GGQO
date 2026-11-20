#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11b：在交错配对口径下重测 B4 强解耦与阶段 9 旧联合搜索。

B4：在 native/cpu/gpu/par_off/fusion_off 五种配置中取首跑最快者。
旧联合：阶段 9 的 200 步梯度 + 融合/预聚合/Pinned 八次探测。
两者随后都与原生交替执行三次，各取中位。
结果：results/stage11b/paired_baselines.json
"""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo import search  # noqa: E402
from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402
from ggqo.representation import QueryGraph  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
PAIRS = 3


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


COVERAGE = load_module("stage9_coverage", ROOT / "scripts/stage9_coverage.py")
INJECT = COVERAGE.INJECT
B4_CONFIGS = {
    "native": [],
    "cpu": ["SET pg_strom.force_device = 'cpu'"],
    "gpu": ["SET pg_strom.force_device = 'gpu'"],
    "par_off": ["SET max_parallel_workers_per_gather = 0"],
    "fusion_off": ["SET pg_strom.enable_fusion = 'off'"],
}


def run_ms(env, sql, stmts, timeout_s=300):
    res = run_psql(env, "tpch", stmts + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                   timeout_s=timeout_s)
    if res.rc != 0 or not res.out.strip():
        return None, (res.err.strip() or f"rc={res.rc}")[:160]
    doc = json.loads(res.out)[0]
    return round(doc["Execution Time"], 1), doc["Plan"]


def measure_config(env, sql, stmts, reps=3):
    """阶段 11 B4 的选配置口径：预热一次后取 reps 次中位。"""
    run_ms(env, sql, stmts)
    vals = []
    for _ in range(reps):
        ms, _ = run_ms(env, sql, stmts)
        if ms is None:
            return None
        vals.append(ms)
    return round(statistics.median(vals), 1)


def paired(env, sql, native_stmts, cand_stmts):
    """原生与候选交替执行，各 PAIRS 次；返回中位与逐次记录。"""
    times = {"native": [], "candidate": []}
    for kind in ["native", "candidate"] * PAIRS:
        ms, err = run_ms(env, sql, native_stmts if kind == "native" else cand_stmts)
        if ms is None:
            return None
        times[kind].append(ms)
    return {"native_median": round(statistics.median(times["native"]), 1),
            "candidate_median": round(statistics.median(times["candidate"]), 1),
            "native_runs": times["native"],
            "candidate_runs": times["candidate"]}


def main() -> int:
    env = load_env(ROOT / "configs/server.yaml")
    tuning = json.loads((ROOT / "results/exp1_structure_gap/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    params = json.loads((ROOT / "results/stage8/estimator.json").read_text())["params"]
    out = {"baselines": ["B4", "stage9_joint"], "pairs": PAIRS, "cases": []}

    for q, (tables, preds) in COVERAGE.CASES.items():
        graph = QueryGraph(tables, preds)
        rows = {t: int(run_psql(env, "tpch", [f"SELECT count(*) FROM {t}"]).out.strip())
                for t in tables}
        widths = {}
        for t in tables:
            widths[t] = int(run_psql(env, "tpch",
                ["SELECT coalesce(max(avg_width), 16) FROM pg_stats "
                 f"WHERE tablename = '{t}'"]).out.strip() or 16)
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")
        n0, h0, _ = result_digest(env, "tpch", sql, base)

        # B4：五种配置各按“预热一次 + 三次中位”测一次，取最快
        b4_ms = {}
        for name, extra in B4_CONFIGS.items():
            b4_ms[name] = measure_config(env, sql, base + extra)
        valid = {k: v for k, v in b4_ms.items() if v is not None}
        b4_best = min(valid, key=lambda k: valid[k]) if valid else None
        b4_paired = None
        b4_equal = None
        if b4_best:
            b4_paired = paired(env, sql, base, base + B4_CONFIGS[b4_best])
            n1, h1, _ = result_digest(env, "tpch", sql, base + B4_CONFIGS[b4_best])
            b4_equal = (n0 == n1 and h0 == h1)

        # 旧联合搜索：200 步梯度 + 八次探测
        grad = search.gradient_device(graph, rows, widths, params, steps=200, lr=1.0)
        probes = []
        for fusion_flag in (False, True):
            for preagg in (False, True):
                for pinned in ("0", "2MB"):
                    stmts = COVERAGE.prelude(base, tables, grad["mask"], grad["cache"],
                                             fusion_flag, preagg, grad["workers"], pinned)
                    ms, plan = run_ms(env, sql, stmts)
                    if ms is None:
                        continue
                    check = INJECT.verify(plan, {
                        "order": tables,
                        "devices": {t: ("gpu" if grad["mask"][i] else "cpu")
                                    for i, t in enumerate(tables)},
                        "workers": grad["workers"]}, graph)
                    probes.append({"fusion": fusion_flag, "preagg": preagg,
                                   "pinned": pinned, "ms": ms,
                                   "verified": check["matched"], "stmts": stmts})
        ok = [p for p in probes if p["verified"]]
        joint_best = min(ok, key=lambda p: p["ms"]) if ok else None
        joint_paired = None
        joint_equal = None
        if joint_best:
            joint_paired = paired(env, sql, base, joint_best["stmts"])
            n1, h1, _ = result_digest(env, "tpch", sql, joint_best["stmts"])
            joint_equal = (n0 == n1 and h0 == h1)

        b4_delta = (round((b4_paired["candidate_median"]
                           / b4_paired["native_median"] - 1) * 100, 2)
                    if b4_paired else None)
        joint_delta = (round((joint_paired["candidate_median"]
                              / joint_paired["native_median"] - 1) * 100, 2)
                       if joint_paired else None)
        rec = {
            "query": q,
            "b4": {"candidates": b4_ms, "best_config": b4_best,
                   "paired": b4_paired,
                   "delta_pct": b4_delta,
                   "gated_delta_pct": min(0.0, b4_delta) if b4_delta is not None else None,
                   "result_equal": b4_equal},
            "stage9_joint": {"gradient": {"mask": grad["mask"], "cache": grad["cache"],
                                          "workers": grad["workers"]},
                             "probes": [{k: p[k] for k in ("fusion", "preagg", "pinned",
                                                          "ms", "verified")}
                                        for p in probes],
                             "best": ({k: joint_best[k] for k in ("fusion", "preagg",
                                                                  "pinned", "ms")}
                                      if joint_best else None),
                             "paired": joint_paired,
                             "delta_pct": joint_delta,
                             "gated_delta_pct": (min(0.0, joint_delta)
                                                 if joint_delta is not None else None),
                             "result_equal": joint_equal},
        }
        out["cases"].append(rec)
        print(json.dumps({"query": q,
                          "b4": rec["b4"]["best_config"],
                          "b4_delta": rec["b4"]["delta_pct"],
                          "joint_delta": rec["stage9_joint"]["delta_pct"]},
                         ensure_ascii=False), flush=True)

    (ROOT / "results/exp4_joint_search").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/exp4_joint_search/paired_baselines.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
