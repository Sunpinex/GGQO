#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11b：三种方法在同一随机交错口径下的对照。

每个查询先各选解：B4（五种配置取最快）、阶段 9 旧联合（梯度 + 八次探测）、
11b 联合（升序 + 方向/Pinned/并行度进模型 + 融合实测）。随后原生与三方法
各五次、顺序随机交错执行，取中位比较。结果：results/stage11b/three_arm.json
"""
from __future__ import annotations

import importlib.util
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo import search  # noqa: E402
from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402
from ggqo.representation import QueryGraph  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
PAIRS = 5
SEED = 20261118
B4_CONFIGS = {
    "native": [],
    "cpu": ["SET pg_strom.force_device = 'cpu'"],
    "gpu": ["SET pg_strom.force_device = 'gpu'"],
    "par_off": ["SET max_parallel_workers_per_gather = 0"],
    "fusion_off": ["SET pg_strom.enable_fusion = 'off'"],
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


COVERAGE = load_module("stage9_coverage", ROOT / "scripts/stage9_coverage.py")
JOINT11B = load_module("stage11b_joint", ROOT / "scripts/stage11b_joint.py")
INJECT = COVERAGE.INJECT


def run_ms(env, sql, stmts, timeout_s=300):
    res = run_psql(env, "tpch", stmts + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                   timeout_s=timeout_s)
    if res.rc != 0 or not res.out.strip():
        return None, (res.err.strip() or f"rc={res.rc}")[:160]
    doc = json.loads(res.out)[0]
    return round(doc["Execution Time"], 1), doc["Plan"]


def measure_config(env, sql, stmts, reps=3):
    run_ms(env, sql, stmts)
    vals = []
    for _ in range(reps):
        ms, _ = run_ms(env, sql, stmts)
        if ms is None:
            return None
        vals.append(ms)
    return round(statistics.median(vals), 1)


def launched_workers(plan):
    stack, values = [plan], []
    while stack:
        node = stack.pop()
        if "Workers Launched" in node:
            values.append(int(node["Workers Launched"]))
        stack.extend(node.get("Plans", []) or [])
    return max(values) if values else 0


def main() -> int:
    env = load_env(ROOT / "configs/server.yaml")
    tuning = json.loads((ROOT / "results/exp1_structure_gap/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    params = json.loads((ROOT / "results/stage8/estimator.json").read_text())["params"]
    cfg = json.loads((ROOT / "configs/stage11b_joint.json").read_text(encoding="utf-8"))
    out = {"pairs": PAIRS, "seed": SEED, "cases": []}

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

        run_ms(env, sql, base)
        native_ref, _ = run_ms(env, sql, base)
        timeout_ms = max(500, 2 * native_ref)
        limit = [f"SET statement_timeout = '{int(timeout_ms)}ms'"]
        n0, h0, _ = result_digest(env, "tpch", sql, base)

        # B4：五种配置各测一次中位，取最快
        b4_ms = {name: measure_config(env, sql, base + extra)
                 for name, extra in B4_CONFIGS.items()}
        valid = {k: v for k, v in b4_ms.items() if v is not None}
        b4_best = min(valid, key=lambda k: valid[k]) if valid else None
        b4_stmts = base + B4_CONFIGS[b4_best] if b4_best else None

        # 阶段 9 旧联合：200 步梯度 + 八次探测
        grad = search.gradient_device(graph, rows, widths, params, steps=200, lr=1.0)
        joint_probes = []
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
                    joint_probes.append({"fusion": fusion_flag, "preagg": preagg,
                                         "pinned": pinned, "ms": ms,
                                         "verified": check["matched"], "stmts": stmts})
        ok = [p for p in joint_probes if p["verified"]]
        joint_best = min(ok, key=lambda p: p["ms"]) if ok else None

        # 11b 联合：升序结构，方向与 Pinned 进模型，融合实测
        probes = []

        def probe(desc, switches):
            stmts = JOINT11B.statements(base, graph, desc, switches, timeout_ms)
            ms, plan = run_ms(env, sql, stmts)
            if ms is None:
                probes.append({"ms": None, "error": plan})
                return None
            check = INJECT.verify(plan, desc, graph)
            probes.append({"ms": ms, "verified": check["matched"],
                           "fusion": switches["fusion"], "preagg": switches["preagg"],
                           "pinned": switches["pinned_mib"],
                           "workers": switches["workers"]})
            if not check["matched"]:
                return None
            return {"ms": ms}

        res = search.joint_search(
            graph, rows, widths, params,
            iters=int(cfg.get("iterations", 80)),
            grad_steps=int(cfg.get("gradient_steps", 200)),
            lr=float(cfg.get("learning_rate", 1.0)),
            workers_choices=tuple(int(w) for w in cfg.get("workers", [0, 2, 4])),
            pinned_choices=tuple(float(str(p).replace("MB", ""))
                                 for p in cfg.get("pinned_candidates", ["0", "2MB"])),
            fusion_choices=tuple(
                (f == "fusion_on", p == "preagg_on")
                for f in cfg.get("fusion_candidates", ["fusion_on", "fusion_off"])
                for p in cfg.get("preagg_candidates", ["preagg_on", "preagg_off"])),
            probe=probe,
            structure=cfg.get("structure", "sampled"),
        )
        desc = res["descriptor"]
        switches = {"workers": res["workers"], "pinned_mib": res["pinned_mib"],
                    "fusion": res["fusion"], "preagg": res["preagg"]}
        bb_stmts = JOINT11B.statements(base, graph, desc, switches, timeout_ms)

        arms = {
            "native": base,
            "b4": b4_stmts,
            "joint9": joint_best["stmts"] if joint_best else None,
            "joint11b": bb_stmts,
        }
        order = [name for name in arms for _ in range(PAIRS)]
        random.Random(SEED + q).shuffle(order)
        times = {name: [] for name in arms}
        plans = {}
        for name in order:
            if arms[name] is None:
                continue
            ms, plan = run_ms(env, sql, limit + arms[name])
            if ms is None:
                continue
            times[name].append(ms)
            if name != "native" and name not in plans:
                plans[name] = plan

        medians = {name: (round(statistics.median(v), 1) if v else None)
                   for name, v in times.items()}
        native_med = medians["native"]
        rec = {"query": q, "native_ref_ms": native_ref,
               "timeout_ms": timeout_ms, "order": order,
               "runs": times, "medians": medians,
               "b4": {"candidates": b4_ms, "best_config": b4_best},
               "joint9": {"gradient": {"mask": grad["mask"], "cache": grad["cache"],
                                       "workers": grad["workers"]},
                          "probes": [{k: p[k] for k in ("fusion", "preagg", "pinned",
                                                       "ms", "verified")}
                                     for p in joint_probes],
                          "best": ({k: joint_best[k] for k in ("fusion", "preagg",
                                                              "pinned", "ms")}
                                   if joint_best else None)},
               "joint11b": {"model_cost_ms": round(res["discrete_cost"], 2),
                            "workers": switches["workers"],
                            "pinned_mib": switches["pinned_mib"],
                            "fusion": switches["fusion"], "preagg": switches["preagg"],
                            "direction_swaps": [j["inner"] for j in desc["joins"]
                                                if j["build"] == "inner"],
                            "order_desc": desc["order"],
                            "probes": probes},
               "delta_pct": {}, "gated_delta_pct": {}, "verified": {},
               "result_equal": {}}
        for name in ("b4", "joint9", "joint11b"):
            if medians[name] is None or native_med is None:
                rec["delta_pct"][name] = None
                rec["gated_delta_pct"][name] = None
            else:
                d = round((medians[name] / native_med - 1) * 100, 2)
                rec["delta_pct"][name] = d
                rec["gated_delta_pct"][name] = min(0.0, d)
            plan = plans.get(name)
            if plan is not None and name != "b4":
                rec["verified"][name] = INJECT.verify(
                    plan, {"order": desc["order"] if name == "joint11b" else tables,
                           "devices": (desc["devices"] if name == "joint11b" else
                                       {t: ("gpu" if grad["mask"][i] else "cpu")
                                        for i, t in enumerate(tables)}),
                           "workers": (switches["workers"] if name == "joint11b"
                                       else grad["workers"])}, graph)["matched"]
                n1, h1, _ = result_digest(env, "tpch", sql, arms[name])
                rec["result_equal"][name] = (n0 == n1 and h0 == h1)
        out["cases"].append(rec)
        print(json.dumps({"query": q, "medians": medians,
                          "delta": rec["delta_pct"], "gated": rec["gated_delta_pct"]},
                         ensure_ascii=False), flush=True)

    (ROOT / "results/exp4_joint_search").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/exp4_joint_search/three_arm.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
