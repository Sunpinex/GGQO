#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11b 第 1 项：联合搜索补全。

对齐 configs/stage11b_joint.json：每轮 200 步梯度，方向与 Pinned 进代价模型，
并行度取 0/2/4，融合与预聚合由实测选择。结果写入 results/stage11b/joint.json。
"""
from __future__ import annotations

import importlib.util
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo import search  # noqa: E402
from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402
from ggqo.labels import plan_pinned  # noqa: E402
from ggqo.representation import QueryGraph  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
CASES = {
    3: (["customer", "orders", "lineitem"],
        {(0, 1): "c_custkey = o_custkey", (1, 2): "o_orderkey = l_orderkey"}),
    5: (["customer", "orders", "lineitem", "supplier", "nation", "region"],
        {(0, 1): "c_custkey = o_custkey", (1, 2): "o_orderkey = l_orderkey",
         (2, 3): "l_suppkey = s_suppkey", (0, 3): "c_nationkey = s_nationkey",
         (3, 4): "s_nationkey = n_nationkey", (4, 5): "n_regionkey = r_regionkey"}),
    6: (["lineitem"], {}),
    10: (["customer", "orders", "lineitem", "nation"],
         {(0, 1): "c_custkey = o_custkey", (1, 2): "o_orderkey = l_orderkey",
          (0, 3): "c_nationkey = n_nationkey"}),
    12: (["lineitem", "orders"],
         {(0, 1): "l_orderkey = o_orderkey"}),
    14: (["lineitem", "part"],
         {(0, 1): "l_partkey = p_partkey"}),
    19: (["part", "lineitem"],
         {(0, 1): "p_partkey = l_partkey"}),
}
SPEC = importlib.util.spec_from_file_location(
    "stage8_inject", Path(__file__).with_name("stage8_inject.py"))
INJECT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INJECT)


def statements(base, graph, desc, switches, timeout_ms):
    """把解码描述与离散开关映射为 GUC；方向写入 pg_strom.join_build。"""
    order_idx = [graph.relations.index(r) for r in desc["order"]]
    scan = ";".join(f"scan:{i + 1}={desc['devices'][r]}"
                    for i, r in enumerate(graph.relations))
    joins = []
    for pos in range(1, len(order_idx)):
        ids = ",".join(str(k + 1) for k in order_idx[:pos + 1])
        prefix_gpu = all(desc["devices"][graph.relations[k]] == "gpu"
                         for k in order_idx[:pos + 1])
        joins.append(f"join:{ids}={'gpu' if prefix_gpu else 'cpu'}")
    device_map = scan + (";" + ";".join(joins) if joins else "")
    builds = []
    for pos, join in enumerate(desc.get("joins", []), start=1):
        if join.get("build") == "inner":
            ids = ",".join(str(k + 1) for k in order_idx[:pos + 1])
            builds.append(f"{ids}={order_idx[pos] + 1}")
    cache_on = all(v == "cached" for v in desc["residency"].values())
    pinned = switches["pinned_mib"]
    pinned_text = "0" if pinned <= 0 else f"{int(pinned)}MB"
    fusion_relids = ",".join(str(v) for v in desc.get("fusion_relids",
                                                      [i + 1 for i in range(len(graph.relations))]))
    return base + [
        f"SET statement_timeout = '{int(timeout_ms)}ms'",
        f"SET pg_strom.device_map = '{device_map}'",
        f"SET pg_strom.join_order = '{','.join(str(i + 1) for i in order_idx)}'",
        f"SET pg_strom.join_build = '{';'.join(builds)}'",
        f"SET pg_strom.enable_gpucache = '{'on' if cache_on else 'off'}'",
        f"SET pg_strom.enable_fusion = 'on'",
        f"SET pg_strom.fusion_map = '{fusion_relids}={'on' if switches['fusion'] else 'off'}'",
        f"SET pg_strom.enable_gpupreagg = '{'on' if switches['preagg'] else 'off'}'",
        f"SET pg_strom.pinned_inner_buffer_threshold = '{pinned_text}'",
        "SET enable_mergejoin = 'off'",
        "SET enable_nestloop = 'off'",
        f"SET max_parallel_workers_per_gather = {switches['workers']}",
    ]


def run_once(env, sql, stmts, timeout_s):
    res = run_psql(env, "tpch", stmts + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                   timeout_s=timeout_s)
    if res.rc != 0 or not res.out.strip():
        return None, (res.err.strip() or f"rc={res.rc}")[:160]
    doc = json.loads(res.out)[0]
    return doc, None


def launched_workers(plan):
    stack, values = [plan], []
    while stack:
        node = stack.pop()
        if "Workers Launched" in node:
            values.append(int(node["Workers Launched"]))
        stack.extend(node.get("Plans", []) or [])
    return max(values) if values else 0


def direction_check(plan, desc):
    """核对最上层连接的实际构建侧是否与解码描述一致。"""
    joins = desc.get("joins", [])
    if not joins:
        return {"expected": None, "observed": [], "matched": True}
    last = joins[-1]
    observed = INJECT.gpu_joins(plan)
    if last["build"] == "outer":
        matched = any(j["probe"] == last["inner"] for j in observed)
        expected = {"probe": last["inner"], "build": "左侧累积子树"}
    else:
        matched = any(last["inner"] in j["build"] for j in observed)
        expected = {"probe": "左侧累积子树", "build": last["inner"]}
    return {"expected": expected, "observed": observed, "matched": matched}


def planning_ms(env, sql, stmts, timeout_s):
    """规划时间：从 EXPLAIN (ANALYZE) 文档的 Planning Time 读取。"""
    doc, _err = run_once(env, sql, list(stmts), timeout_s=timeout_s)
    if doc is None:
        return None
    value = doc.get("Planning Time")
    return round(float(value), 2) if value is not None else None


def peak_memory(env, sql, stmts, timeout_s):
    """执行一次并每 50 ms 采样 pgstrom.gpu_mem_info()，取峰值占用。"""
    cmd = [env.psql, "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1",
           "-p", str(env.port), "-d", "tpch"]
    for stmt in stmts:
        cmd += ["-c", stmt]
    cmd += ["-c", f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    min_free, total = None, None
    while proc.poll() is None:
        res = run_psql(env, "tpch", ["SELECT pgstrom.gpu_mem_info()"], timeout_s=10)
        try:
            free, tot = (int(x) for x in res.out.strip().split(","))
            min_free = free if min_free is None else min(min_free, free)
            total = tot
        except Exception:
            pass
        time.sleep(0.05)
    out, err = proc.communicate()
    if proc.returncode != 0:
        return None
    doc = json.loads(out)[0]
    used = None
    if min_free is not None and total:
        used = round((total - min_free) / (1024 * 1024), 1)
    return {"peak_used_mib": used, "ms": round(doc["Execution Time"], 1)}


def measure_pair(env, sql, native_stmts, candidate_stmts, pairs, timeout_s):
    """原生与采用方案交错执行，各取 pairs 次中位。"""
    times = {"native": [], "candidate": []}
    plan, err = None, None
    for kind in ["native", "candidate"] * pairs:
        doc, run_err = run_once(env, sql,
                                native_stmts if kind == "native" else candidate_stmts,
                                timeout_s=timeout_s)
        if doc is None:
            err = run_err
            continue
        times[kind].append(round(doc["Execution Time"], 1))
        if kind == "candidate":
            plan = doc["Plan"]
    return times, plan, err


def main() -> int:
    cfg = json.loads((ROOT / "configs/stage11b_joint.json").read_text(encoding="utf-8"))
    env = load_env(ROOT / "configs/server.yaml")
    tuning = json.loads((ROOT / "results/exp1_structure_gap/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    params = json.loads((ROOT / "results/stage8/estimator.json").read_text())["params"]
    reps = int(cfg.get("reps", 3))
    warmup = int(cfg.get("warmup", 1))
    pinned_choices = tuple(float(str(p).replace("MB", ""))
                           for p in cfg.get("pinned_candidates", ["0", "2MB"]))
    out = {"version": cfg.get("version"), "config": cfg, "cases": []}

    for q, (tables, preds) in CASES.items():
        graph = QueryGraph(tables, preds)
        rows = {t: int(run_psql(env, "tpch", [f"SELECT count(*) FROM {t}"]).out.strip())
                for t in tables}
        widths = {}
        for t in tables:
            widths[t] = int(run_psql(env, "tpch",
                ["SELECT coalesce(max(avg_width), 16) FROM pg_stats "
                 f"WHERE tablename = '{t}'"]).out.strip() or 16)
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")

        for _ in range(warmup):
            run_once(env, sql, base, timeout_s=300)
        doc, err = run_once(env, sql, base, timeout_s=300)
        if doc is None:
            raise RuntimeError(f"native failed: {err}")
        native_ref = round(doc["Execution Time"], 1)
        n0, h0, _ = result_digest(env, "tpch", sql, base)
        timeout_ms = max(500, 2 * native_ref)
        probes = []

        def probe(desc, switches):
            stmts = statements(base, graph, desc, switches, timeout_ms)
            doc, err = run_once(env, sql, stmts,
                                timeout_s=max(60, timeout_ms / 1000 + 30))
            record = {"workers": switches["workers"],
                      "pinned_mib": switches["pinned_mib"],
                      "fusion": switches["fusion"], "preagg": switches["preagg"]}
            if doc is None:
                record.update({"ms": None, "error": err})
                probes.append(record)
                return None
            check = INJECT.verify(doc["Plan"], desc, graph)
            record.update({"ms": round(doc["Execution Time"], 1),
                           "workers_launched": launched_workers(doc["Plan"]),
                           "pinned_used": plan_pinned(doc["Plan"]),
                           "plan_verified": check["matched"],
                           "direction": direction_check(doc["Plan"], desc),
                           "mismatches": check["mismatches"][:4]})
            probes.append(record)
            if not check["matched"]:
                return None
            return {"ms": record["ms"], "plan": doc["Plan"]}

        t0 = time.monotonic()
        structure_used = cfg.get("structure", "sampled")
        search_kwargs = dict(
            iters=int(cfg.get("iterations", 80)),
            grad_steps=int(cfg.get("gradient_steps", 200)),
            lr=float(cfg.get("learning_rate", 1.0)),
            workers_choices=tuple(int(w) for w in cfg.get("workers", [0, 2, 4])),
            pinned_choices=pinned_choices,
            preagg_choices=tuple(p == "preagg_on"
                                 for p in cfg.get("preagg_candidates",
                                                  ["preagg_on", "preagg_off"])),
            probe=probe,
        )
        res = search.joint_search(graph, rows, widths, params,
                                  structure=structure_used, **search_kwargs)
        raised = False
        if res["measured_ms"] is None and structure_used != "ascending":
            # 结构采样的候选全部不可用时，回退升序结构再搜一次
            t1 = time.monotonic()
            res = search.joint_search(graph, rows, widths, params,
                                      structure="ascending", **search_kwargs)
            search_ms = (time.monotonic() - t0) * 1000
            structure_used = "ascending-fallback"
            raised = True
        search_ms = (time.monotonic() - t0) * 1000
        desc = res["descriptor"]
        solution = res["solution"]
        switches = {"workers": res["workers"], "pinned_mib": res["pinned_mib"],
                    "fusion": res["fusion"], "preagg": res["preagg"]}
        stmts = statements(base, graph, desc, switches, timeout_ms)
        run_timeout = max(60, timeout_ms / 1000 + 30)
        run_once(env, sql, stmts, timeout_s=run_timeout)
        times, plan, err = measure_pair(env, sql, base, stmts, reps, run_timeout)
        retry = None
        if not times["candidate"] and times["native"]:
            # 候选全部超过 max(500, 2×native) 时限时，放宽到 4×native 再测一次
            retry_timeout = max(2000, 4 * statistics.median(times["native"]))
            stmts_retry = statements(base, graph, desc, switches, retry_timeout)
            retry_runout = max(60, retry_timeout / 1000 + 30)
            retry_times, retry_plan, retry_err = measure_pair(
                env, sql, base, stmts_retry, reps, retry_runout)
            retry = {"timeout_ms": retry_timeout,
                     "candidate_ms": retry_times["candidate"],
                     "native_ms": retry_times["native"]}
            if retry_times["candidate"]:
                stmts, times, plan, err = stmts_retry, retry_times, retry_plan, retry_err
        paired = len(times["native"]) == reps and len(times["candidate"]) == reps
        native_warm = round(statistics.median(times["native"]), 1) if times["native"] else None
        cand_warm = round(statistics.median(times["candidate"]), 1) if times["candidate"] else None
        checked, equal, actual_workers, direction = None, False, None, None
        if paired and plan is not None:
            checked = INJECT.verify(plan, desc, graph)
            direction = direction_check(plan, desc)
            actual_workers = launched_workers(plan)
            n1, h1, _ = result_digest(env, "tpch", sql, stmts)
            equal = h0 == h1 and n0 == n1
        fallback = not paired or cand_warm is None or cand_warm > native_warm
        plan_ms = planning_ms(env, sql, base, run_timeout)
        peak = peak_memory(env, sql, stmts, run_timeout) if cand_warm else None
        cache_on = bool(solution.residency[0] > 0)
        case = {
            "query": q, "tables": len(tables), "native_warm_ms": native_warm,
            "search_ms": round(search_ms, 1),
            "structure": structure_used,
            "structure_fallback": raised,
            "planning_ms": plan_ms,
            "peak_used_mib": peak["peak_used_mib"] if peak else None,
            "cache": cache_on,
            "first_candidate_ms": (times["candidate"][0] if times["candidate"] else None),
            "retry": retry,
            "model_cost_ms": round(res["discrete_cost"], 2),
            "relaxed_cost_ms": round(res["relaxed_cost"], 2) if res["relaxed_cost"] else None,
            "gap": round(res["gap"], 4) if res["gap"] is not None else None,
            "probe_best_ms": res["measured_ms"],
            "probes": res["probes"],
            "order": desc["order"],
            "devices": desc["devices"],
            "direction_swaps": [j["inner"] for j in desc["joins"] if j["build"] == "inner"],
            "workers_requested": switches["workers"],
            "workers_launched": actual_workers,
            "pinned_mib": switches["pinned_mib"],
            "fusion": switches["fusion"],
            "preagg": switches["preagg"],
            "validated_ms": cand_warm,
            "paired_order": ["native", "candidate"] * reps,
            "paired_native_ms": times["native"],
            "paired_candidate_ms": times["candidate"],
            "fallback": fallback,
            "final_ms": native_warm if fallback else cand_warm,
            "final_delta_pct": 0.0 if fallback else
                round((cand_warm / native_warm - 1) * 100, 2),
            "result_equal": equal,
            "plan_verified": checked["matched"] if checked else None,
            "direction": direction,
            "pinned_used": plan_pinned(plan) if plan else None,
            "errors": err,
            "trace": res["trace"],
            "probe_records": probes,
        }
        out["cases"].append(case)
        print(json.dumps({k: case[k] for k in
                          ("query", "native_warm_ms", "validated_ms", "fallback",
                           "final_delta_pct", "probes", "workers_requested",
                           "workers_launched", "pinned_mib", "fusion", "preagg")},
                         ensure_ascii=False), flush=True)
    (ROOT / "results/exp4_joint_search").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/exp4_joint_search/joint.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
