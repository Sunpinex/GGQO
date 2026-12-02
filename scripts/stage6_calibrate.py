#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6 本机微基准标定与硬件参数拟合脚本。

覆盖六类微基准并结合本机已有 PCIe 带宽与单卡 Pinned 两分区实测，
以 Byte 与 ms 为统一基准单位输出 configs/hardware_config.json。
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, nnls

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import explain_json, run_psql  # noqa: E402
from ggqo.gpu_memory import GpuMemorySampler  # noqa: E402
from ggqo.labels import plan_fallback_rows  # noqa: E402
from ggqo.plan import device, provider, summarize, walk  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "local.yaml"
DEFAULT_BANDWIDTH_CSV = (
    ROOT / "results_local" / "calibration"
    / "scan-join-20261127-181643.lSZVOF" / "bandwidth.csv"
)
DEFAULT_PINNED_SUMMARY = (
    ROOT / "results_local" / "acceptance"
    / "stage5-pinned-probes-20261130-103506.y3ipVy3F" / "summary.json"
)
DEFAULT_GPU_MEM_SUMMARY = (
    ROOT / "results_local" / "acceptance"
    / "stage5-gpu-memory-20261130-102047.eqjofdPV" / "summary.json"
)
DEFAULT_ENV_JSON = ROOT / "configs" / "env_local.json"


def _base_gucs(mode: str, *, workers: int = 0, extra: list[str] | None = None) -> list[str]:
    stmts = [
        "SET statement_timeout = '90s'",
        "SET jit = off",
        f"SET max_parallel_workers_per_gather = {workers}",
    ]
    if workers > 0:
        stmts += [
            "SET min_parallel_table_scan_size = 0",
            "SET min_parallel_index_scan_size = 0",
            "SET parallel_setup_cost = 0",
            "SET parallel_tuple_cost = 0",
        ]
    if mode == "cpu":
        stmts += ["SET pg_strom.enabled = off"]
    elif mode == "gpu":
        stmts += [
            "SET pg_strom.enabled = on",
            "SET pg_strom.cpu_fallback = off",
            "SET pg_strom.gpu_setup_cost = 0",
            "SET pg_strom.gpu_tuple_cost = 0",
            "SET pg_strom.gpu_operator_cost = 0",
            "SET pg_strom.explain_developer_mode = on",
        ]
    else:
        raise ValueError(f"未知模式：{mode}")
    if extra:
        stmts.extend(extra)
    return stmts


def _extract_nodes(plan: dict) -> list[dict]:
    """提取物理节点耗时、行数、宽度与 PG-Strom 关键计数器。"""
    nodes = []
    for nid, node in walk(plan):
        loops = int(node.get("Actual Loops") or 0)
        tot = float(node.get("Actual Total Time") or 0.0) * loops
        children = node.get("Plans") or []
        child_tot = sum(
            float(c.get("Actual Total Time") or 0.0) * int(c.get("Actual Loops") or 0)
            for c in children
        )
        # 并行 Gather 节点的 Actual Total Time 已是总墙钟时间，子节点按单进程计
        is_gather = node.get("Node Type") in ("Gather", "Gather Merge")
        self_ms = max(0.0, tot - (float(children[0].get("Actual Total Time") or 0.0) if (is_gather and children) else child_tot))
        nodes.append({
            "id": nid,
            "type": node.get("Node Type"),
            "provider": provider(node),
            "device": device(node),
            "relation": node.get("Relation Name"),
            "alias": node.get("Alias"),
            "plan_rows": float(node.get("Plan Rows") or 0.0),
            "plan_width": float(node.get("Plan Width") or 0.0),
            "actual_rows": float(node.get("Actual Rows") or 0.0),
            "actual_loops": loops,
            "actual_startup_ms": float(node.get("Actual Startup Time") or 0.0),
            "actual_total_ms": float(node.get("Actual Total Time") or 0.0),
            "total_cost": float(node.get("Total Cost") or 0.0),
            "startup_cost": float(node.get("Startup Cost") or 0.0),
            "self_ms": round(self_ms, 4),
            "parallel_aware": bool(node.get("Parallel Aware")),
            "workers_planned": int(node.get("Workers Planned") or 0),
            "workers_launched": int(node.get("Workers Launched") or 0),
            "gpu_join_buffer_usage": node.get("GpuJoin buffer usage"),
            "gpu_scan_counters": node.get("GPU Scan Counters"),
            "gpu_cache_counters": {
                k: v for k, v in node.items() if k.startswith("GPU-Cache Counters")
            },
            "gpu_pinned_counters": node.get("GPU Pinned Counters"),
            "join_depths": sum(1 for k in node if k.startswith("GPU Join Quals [")),
        })
    return nodes


def _parse_bytes(text: str | None) -> int | None:
    if not text or not isinstance(text, str):
        return None
    s = text.strip()
    # 例如 "72.01MB" 或 "483.33KB" 或 "1.12GB" 或 "65536B"
    import re
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(B|KB|MB|GB|KiB|MiB|GiB)\b", s)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2)
    scale = {
        "B": 1,
        "KB": 1024, "KiB": 1024,
        "MB": 1024 ** 2, "MiB": 1024 ** 2,
        "GB": 1024 ** 3, "GiB": 1024 ** 3,
    }[unit]
    return int(round(val * scale))


def measure_sql(
    env, db: str, sql: str, prelude: list[str], *,
    reps: int = 3, warmup: bool = True, expect_device: str | None = None,
    sample_gpu_mem: bool = False,
) -> dict:
    """预热后执行 reps 次 EXPLAIN ANALYZE，返回中位耗时与代表性节点摘要。"""
    if warmup:
        explain_json(env, db, sql, prelude)
    runs = []
    for _ in range(reps):
        if sample_gpu_mem:
            with GpuMemorySampler(interval_ms=20) as sampler:
                doc, res = explain_json(env, db, sql, prelude)
            mem_report = sampler.report()
        else:
            doc, res = explain_json(env, db, sql, prelude)
            mem_report = None
        plan = doc["Plan"]
        summ = summarize(plan)
        fb = plan_fallback_rows(plan)
        if expect_device == "gpu":
            if summ["gpu_executed_nodes"] <= 0:
                raise RuntimeError(f"期望 GPU 执行但无 GPU 节点：{summ['gpu_providers']}")
            if fb > 0:
                raise RuntimeError(f"GPU 执行出现 CPU 回退：fallback_rows={fb}")
        elif expect_device == "cpu" and summ["gpu_executed_nodes"] > 0:
            raise RuntimeError(f"期望纯 CPU 执行但出现 GPU 节点：{summ['gpu_providers']}")
        runs.append({
            "execution_ms": float(doc["Execution Time"]),
            "planning_ms": float(doc["Planning Time"]),
            "total_cost": float(plan.get("Total Cost") or 0.0),
            "workers_planned": summ["workers_planned"],
            "workers_launched": summ["workers_launched"],
            "gpu_providers": summ["gpu_providers"],
            "fallback_rows": fb,
            "nodes": _extract_nodes(plan),
            "gpu_memory": mem_report,
        })
    order = sorted(range(len(runs)), key=lambda idx: runs[idx]["execution_ms"])
    med = runs[order[len(order) // 2]]
    return {
        "sql": sql,
        "reps": reps,
        "median_execution_ms": round(med["execution_ms"], 4),
        "all_execution_ms": [round(r["execution_ms"], 4) for r in runs],
        "total_cost": med["total_cost"],
        "workers_planned": med["workers_planned"],
        "workers_launched": med["workers_launched"],
        "gpu_providers": med["gpu_providers"],
        "fallback_rows": med["fallback_rows"],
        "nodes": med["nodes"],
        "gpu_memory": med["gpu_memory"],
    }


def _table_stats(env, db: str) -> dict[str, dict]:
    q = """
    SELECT CASE WHEN n.nspname='public' THEN c.relname ELSE n.nspname || '.' || c.relname END AS tbl,
           c.reltuples::bigint AS rows,
           pg_relation_size(c.oid) AS rel_bytes
    FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE n.nspname NOT IN ('pg_catalog','information_schema') AND c.relkind = 'r';
    """
    res = run_psql(env, db, [q])
    out = {}
    for line in res.out.splitlines():
        if not line.strip():
            continue
        tbl, rows, rel_bytes = line.split("|")
        r = max(1, int(rows))
        b = int(rel_bytes)
        out[tbl] = {"rows": r, "rel_bytes": b, "avg_row_bytes": round(b / r, 2)}
    return out


# ---------------------------------------------------------------------------
# 六类微基准采集
# ---------------------------------------------------------------------------

def run_suite_scan_unpack(env, reps: int) -> dict:
    """套件 1：宽窄扫描对照与 GPU->CPU KDS 元组回传解包标定。"""
    print("[Suite 1/6] scan_unpack ...", flush=True)
    stats = _table_stats(env, "tpch")
    cpu_pre = _base_gucs("cpu", workers=0)
    gpu_pre = _base_gucs("gpu", workers=0)

    scan_cases = [
        ("narrow_supplier", "supplier", "SELECT count(*) FROM supplier"),
        ("narrow_copies", "ggqo_stage4_wide_20261128.copies",
         "SELECT count(*) FROM ggqo_stage4_wide_20261128.copies"),
        ("narrow_customer", "customer", "SELECT count(*) FROM customer"),
        ("narrow_part", "part", "SELECT count(*) FROM part"),
        ("narrow_partsupp", "partsupp", "SELECT count(*) FROM partsupp"),
        ("narrow_orders", "orders", "SELECT count(*) FROM orders"),
        ("narrow_lineitem", "lineitem", "SELECT count(*) FROM lineitem"),
        ("wide_partsupp", "partsupp",
         "SELECT count(*), sum(ps_availqty), sum(ps_supplycost), sum(ps_partkey), sum(ps_suppkey) FROM partsupp"),
        ("wide_orders", "orders",
         "SELECT count(*), sum(o_totalprice), min(o_orderdate), max(o_shippriority), sum(o_custkey) FROM orders"),
        ("wide_lineitem", "lineitem",
         "SELECT count(*), sum(l_extendedprice), sum(l_quantity), sum(l_discount), sum(l_tax), "
         "min(l_shipdate), max(l_commitdate), max(l_receiptdate) FROM lineitem"),
        ("wide_probe_65k", "ggqo_stage4_wide_20261128.probe",
         "SELECT count(*), sum(k) FROM ggqo_stage4_wide_20261128.probe WHERE length(payload) > 0"),
        ("wide_diag_700k", "ggqo_stage4_pinned_diag_20261128.build",
         "SELECT count(*), sum(k) FROM ggqo_stage4_pinned_diag_20261128.build WHERE length(payload) > 0"),
    ]
    scans = {}
    for name, tbl, sql in scan_cases:
        cpu_m = measure_sql(env, "tpch", sql, cpu_pre, reps=reps, expect_device="cpu")
        gpu_m = measure_sql(env, "tpch", sql, gpu_pre, reps=reps, expect_device="gpu")
        scans[name] = {
            "table": tbl,
            "table_stats": stats.get(tbl, {}),
            "cpu": cpu_m,
            "gpu": gpu_m,
        }
        print(f"  scan {name:18s}: cpu={cpu_m['median_execution_ms']:8.2f}ms  gpu={gpu_m['median_execution_ms']:8.2f}ms", flush=True)

    # GPU->CPU KDS 解包：同一 lineitem 扫描，变化返回给 CPU Aggregate 的行数与列宽
    gpu_no_preagg = _base_gucs("gpu", workers=0, extra=["SET pg_strom.enable_gpupreagg = off"])
    unpack_cases = [
        ("narrow_10k", "SELECT count(*), sum(l_orderkey) FROM lineitem WHERE l_orderkey <= 10000"),
        ("narrow_100k", "SELECT count(*), sum(l_orderkey) FROM lineitem WHERE l_orderkey <= 100000"),
        ("narrow_500k", "SELECT count(*), sum(l_orderkey) FROM lineitem WHERE l_orderkey <= 500000"),
        ("narrow_1500k", "SELECT count(*), sum(l_orderkey) FROM lineitem WHERE l_orderkey <= 1500000"),
        ("narrow_3000k", "SELECT count(*), sum(l_orderkey) FROM lineitem WHERE l_orderkey <= 3000000"),
        ("narrow_6000k", "SELECT count(*), sum(l_orderkey) FROM lineitem WHERE l_orderkey <= 6000000"),
        ("wide_100k",
         "SELECT count(*), sum(l_orderkey), sum(l_partkey), sum(l_suppkey), sum(l_quantity), "
         "sum(l_extendedprice), sum(l_discount), sum(l_tax) FROM lineitem WHERE l_orderkey <= 100000"),
        ("wide_1500k",
         "SELECT count(*), sum(l_orderkey), sum(l_partkey), sum(l_suppkey), sum(l_quantity), "
         "sum(l_extendedprice), sum(l_discount), sum(l_tax) FROM lineitem WHERE l_orderkey <= 1500000"),
        ("wide_6000k",
         "SELECT count(*), sum(l_orderkey), sum(l_partkey), sum(l_suppkey), sum(l_quantity), "
         "sum(l_extendedprice), sum(l_discount), sum(l_tax) FROM lineitem WHERE l_orderkey <= 6000000"),
    ]
    kds_unpack = {}
    for name, sql in unpack_cases:
        gpu_m = measure_sql(env, "tpch", sql, gpu_no_preagg, reps=reps, expect_device="gpu")
        gnode = next((n for n in gpu_m["nodes"] if n["provider"] == "GpuScan"), None)
        kds_unpack[name] = {
            "gpu": gpu_m,
            "gpuscan_ms": gnode["actual_total_ms"] if gnode else None,
            "out_rows": gnode["actual_rows"] if gnode else None,
            "out_width": gnode["plan_width"] if gnode else None,
        }
        print(
            f"  kds  {name:14s}: total={gpu_m['median_execution_ms']:8.2f}ms  "
            f"gpuscan={kds_unpack[name]['gpuscan_ms']:8.2f}ms  "
            f"out_rows={int(kds_unpack[name]['out_rows'] or 0)}  w={kds_unpack[name]['out_width']}",
            flush=True,
        )
    return {"table_stats": stats, "scans": scans, "kds_unpack": kds_unpack}


def run_suite_joins_ops(env, reps: int) -> dict:
    """套件 2：独立连接（构建/探测/物化）与真实物理算子速率标定。"""
    print("[Suite 2/6] joins_ops ...", flush=True)
    cpu_hash_pre = _base_gucs(
        "cpu", workers=0, extra=["SET enable_mergejoin = off", "SET enable_nestloop = off"]
    )
    gpu_pre = _base_gucs("gpu", workers=0)

    # 2a. Hash Join 构建侧变化 + 探测侧变化 + 输出变化
    hash_cases = [
        # 固定探测 (~1.5M lineitem)，变化构建表
        ("build_supplier_p1500k",
         "SELECT count(*) FROM lineitem l JOIN supplier s ON l.l_suppkey = s.s_suppkey WHERE l.l_orderkey <= 1500000"),
        ("build_part_p1500k",
         "SELECT count(*) FROM lineitem l JOIN part p ON l.l_partkey = p.p_partkey WHERE l.l_orderkey <= 1500000"),
        ("build_partsupp_p1500k",
         "SELECT count(*) FROM lineitem l JOIN partsupp ps ON l.l_partkey = ps.ps_partkey AND l.l_suppkey = ps.ps_suppkey WHERE l.l_orderkey <= 1500000"),
        ("build_orders_p1500k",
         "SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey = o.o_orderkey WHERE l.l_orderkey <= 1500000"),
        # 固定构建 (orders 1.5M)，变化探测侧 lineitem
        ("probe_100k_borders",
         "SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey = o.o_orderkey WHERE l.l_orderkey <= 100000"),
        ("probe_600k_borders",
         "SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey = o.o_orderkey WHERE l.l_orderkey <= 600000"),
        ("probe_3000k_borders",
         "SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey = o.o_orderkey WHERE l.l_orderkey <= 3000000"),
        ("probe_6000k_borders",
         "SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey = o.o_orderkey"),
        # 固定构建 (supplier 10k)，变化探测侧 lineitem
        ("probe_600k_bsupp",
         "SELECT count(*) FROM lineitem l JOIN supplier s ON l.l_suppkey = s.s_suppkey WHERE l.l_orderkey <= 600000"),
        ("probe_3000k_bsupp",
         "SELECT count(*) FROM lineitem l JOIN supplier s ON l.l_suppkey = s.s_suppkey WHERE l.l_orderkey <= 3000000"),
        ("probe_6000k_bsupp",
         "SELECT count(*) FROM lineitem l JOIN supplier s ON l.l_suppkey = s.s_suppkey"),
        # 输出物化变化（宽输出、不同连接过滤选择率）
        ("out_orders_narrow",
         "SELECT count(*), sum(l.l_extendedprice + o.o_totalprice) FROM lineitem l JOIN orders o "
         "ON l.l_orderkey = o.o_orderkey WHERE l.l_orderkey <= 1500000 AND l.l_linenumber = 1"),
        ("out_orders_wide",
         "SELECT count(*), sum(l.l_extendedprice + o.o_totalprice), sum(l.l_quantity), sum(l.l_discount) "
         "FROM lineitem l JOIN orders o ON l.l_orderkey = o.o_orderkey WHERE l.l_orderkey <= 1500000"),
    ]
    hash_joins = {}
    for name, sql in hash_cases:
        cpu_m = measure_sql(env, "tpch", sql, cpu_hash_pre, reps=reps, expect_device="cpu")
        extra_gpu = []
        if name.startswith("probe_") and name.endswith("_borders"):
            extra_gpu = ["SET pg_strom.device_map = 'scan:l=gpu;scan:o=gpu;join:l+o=gpu'"]
        elif name.startswith("probe_") and name.endswith("_bsupp"):
            extra_gpu = ["SET pg_strom.device_map = 'scan:l=gpu;scan:s=gpu;join:l+s=gpu'"]
        gpu_m = measure_sql(env, "tpch", sql, _base_gucs("gpu", workers=0, extra=extra_gpu), reps=reps, expect_device="gpu")
        hash_joins[name] = {"cpu": cpu_m, "gpu": gpu_m}
        print(f"  hash {name:22s}: cpu={cpu_m['median_execution_ms']:8.2f}ms  gpu={gpu_m['median_execution_ms']:8.2f}ms", flush=True)

    # 2b. 参数化索引探查（Nested Loop + Index Scan on partsupp）
    idx_pre = _base_gucs(
        "cpu", workers=0,
        extra=["SET enable_hashjoin = off", "SET enable_mergejoin = off",
               "SET enable_seqscan = off", "SET enable_bitmapscan = off"],
    )
    index_probes = {}
    for k in (1000, 5000, 20000, 50000):
        sql = (
            f"SELECT count(*), sum(ps.ps_availqty) FROM part p JOIN partsupp ps "
            f"ON p.p_partkey = ps.ps_partkey WHERE p.p_partkey <= {k}"
        )
        m = measure_sql(env, "tpch", sql, idx_pre, reps=reps, expect_device="cpu")
        index_probes[f"k_{k}"] = m
        print(f"  idx  k={k:<6d}: cpu={m['median_execution_ms']:8.2f}ms", flush=True)

    # 2c. Materialize + Nested Loop 二次重扫（无索引）
    nl_mat_pre = _base_gucs(
        "cpu", workers=0,
        extra=["SET enable_hashjoin = off", "SET enable_mergejoin = off",
               "SET enable_indexscan = off", "SET enable_bitmapscan = off",
               "SET enable_indexonlyscan = off"],
    )
    nl_materialize = {}
    for outer_k, inner_m in [(100, 2000), (500, 2000), (1000, 5000), (2000, 5000), (2000, 10000)]:
        sql = (
            f"SELECT count(*) FROM customer c JOIN supplier s ON c.c_nationkey = s.s_nationkey "
            f"WHERE c.c_custkey <= {outer_k} AND s.s_suppkey <= {inner_m}"
        )
        m = measure_sql(env, "tpch", sql, nl_mat_pre, reps=reps, expect_device="cpu")
        nl_materialize[f"o{outer_k}_i{inner_m}"] = m
        print(f"  nlmt o={outer_k:<4d} i={inner_m:<5d}: cpu={m['median_execution_ms']:8.2f}ms", flush=True)

    # 2d. Merge Join & Sort
    merge_pre = _base_gucs(
        "cpu", workers=0,
        extra=["SET enable_hashjoin = off", "SET enable_nestloop = off"],
    )
    merge_sort = {}
    for k in (100000, 500000, 1500000, 6000000):
        sql = (
            f"SELECT count(*), sum(o.o_totalprice) FROM orders o JOIN customer c "
            f"ON o.o_custkey = c.c_custkey WHERE o.o_orderkey <= {k}"
        )
        m = measure_sql(env, "tpch", sql, merge_pre, reps=reps, expect_device="cpu")
        merge_sort[f"k_{k}"] = m
        print(f"  mrg  k={k:<7d}: cpu={m['median_execution_ms']:8.2f}ms", flush=True)

    # 2e. CPU Aggregate vs GpuPreAgg（变化分组数）
    cpu_pre = _base_gucs("cpu", workers=0)
    agg_cases = [
        ("orders_g3", "SELECT o_orderstatus, count(*), sum(o_totalprice) FROM orders GROUP BY 1"),
        ("orders_g2400", "SELECT o_orderdate, count(*), sum(o_totalprice) FROM orders GROUP BY 1"),
        ("orders_g100k", "SELECT o_custkey, count(*), sum(o_totalprice) FROM orders GROUP BY 1"),
        ("lineitem_g4", "SELECT l_returnflag, l_linestatus, count(*), sum(l_extendedprice) FROM lineitem GROUP BY 1, 2"),
        ("lineitem_g2500", "SELECT l_shipdate, count(*), sum(l_extendedprice) FROM lineitem GROUP BY 1"),
        ("lineitem_g200k", "SELECT l_partkey, count(*), sum(l_extendedprice) FROM lineitem GROUP BY 1"),
        ("lineitem_g1500k", "SELECT l_orderkey, count(*), sum(l_extendedprice) FROM lineitem GROUP BY 1"),
    ]
    aggregates = {}
    for name, sql in agg_cases:
        cpu_m = measure_sql(env, "tpch", sql, cpu_pre, reps=reps, expect_device="cpu")
        gpu_m = measure_sql(env, "tpch", sql, gpu_pre, reps=reps, expect_device="gpu")
        aggregates[name] = {"cpu": cpu_m, "gpu": gpu_m}
        print(f"  agg  {name:16s}: cpu={cpu_m['median_execution_ms']:8.2f}ms  gpu={gpu_m['median_execution_ms']:8.2f}ms", flush=True)

    return {
        "hash_joins": hash_joins,
        "index_probes": index_probes,
        "nl_materialize": nl_materialize,
        "merge_sort": merge_sort,
        "aggregates": aggregates,
    }


def run_suite_parallel(env, reps: int) -> dict:
    """套件 3：本机 CPU (0/1/2/4/8) 与 GPU (0/1/2/4) 并行缩放及 Gather 开销。"""
    print("[Suite 3/6] parallel ...", flush=True)
    cpu_queries = {
        "cpu_scan_lineitem": "SELECT count(*), sum(l_extendedprice) FROM lineitem",
        "cpu_hash_l_o": (
            "SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey = o.o_orderkey"
        ),
    }
    cpu_results = {}
    for name, sql in cpu_queries.items():
        cpu_results[name] = {}
        extra = ["SET enable_mergejoin = off", "SET enable_nestloop = off"] if "hash" in name else None
        for w in (0, 1, 2, 4, 8):
            pre = _base_gucs("cpu", workers=w, extra=extra)
            m = measure_sql(env, "tpch", sql, pre, reps=reps, expect_device="cpu")
            cpu_results[name][str(w)] = m
            print(
                f"  cpu-par {name:18s} w={w} (launched={m['workers_launched']}): {m['median_execution_ms']:8.2f}ms",
                flush=True,
            )

    gpu_queries = {
        "gpu_preagg_lineitem": (
            "SELECT l_returnflag, l_linestatus, count(*), sum(l_extendedprice) FROM lineitem GROUP BY 1, 2",
            [],
        ),
        "gpu_scan_unpack_3m": (
            "SELECT count(*), sum(l_orderkey) FROM lineitem WHERE l_orderkey <= 3000000",
            ["SET pg_strom.enable_gpupreagg = off"],
        ),
        "gpu_join_l_o": (
            "SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey = o.o_orderkey",
            [],
        ),
    }
    gpu_results = {}
    for name, (sql, extra) in gpu_queries.items():
        gpu_results[name] = {}
        for w in (0, 1, 2, 4):
            pre = _base_gucs("gpu", workers=w, extra=extra)
            m = measure_sql(env, "tpch", sql, pre, reps=reps, expect_device="gpu")
            gpu_results[name][str(w)] = m
            print(
                f"  gpu-par {name:20s} w={w} (launched={m['workers_launched']}): {m['median_execution_ms']:8.2f}ms",
                flush=True,
            )

    return {"cpu": cpu_results, "gpu": gpu_results}


def run_suite_cache_fusion(env, reps: int) -> dict:
    """套件 4：大表 GPU-Cache 开关对照与融合/多深度流水线标定。"""
    print("[Suite 4/6] cache_fusion ...", flush=True)
    # 4a. 大表 GPU-Cache（150 万行 orders 数值/日期列，隔离临时 schema 用完清理）
    schema = "ggqo_stage6_cache_tmp"
    cache_out: dict = {}
    setup_sql = [
        f"DROP SCHEMA IF EXISTS {schema} CASCADE",
        f"CREATE SCHEMA {schema}",
        f"""CREATE TABLE {schema}.cache_orders (
            o_orderkey integer,
            o_custkey integer,
            o_totalprice numeric(15,2),
            o_orderdate date,
            o_shippriority integer
        )""",
        f"""CREATE TRIGGER sync_cache
            AFTER INSERT OR UPDATE OR DELETE ON {schema}.cache_orders
            FOR EACH ROW
            EXECUTE FUNCTION pgstrom.gpucache_sync_trigger('gpumask=1,cache_size=512MB')""",
        f"""INSERT INTO {schema}.cache_orders
            SELECT o_orderkey, o_custkey, o_totalprice, o_orderdate, o_shippriority FROM public.orders""",
        "SELECT pgstrom.gpucache_apply_redo()",
        f"ANALYZE {schema}.cache_orders",
    ]
    try:
        res_setup = run_psql(env, "tpch", setup_sql, timeout_s=180)
        if res_setup.rc != 0:
            raise RuntimeError(f"GPU-Cache 实验表创建失败：{res_setup.err.strip()}")
        # 等待并确认 redo 已同步完成
        info_res = run_psql(
            env, "tpch",
            [f"SELECT pgstrom.gpucache_apply_redo(); SELECT * FROM pgstrom.gpucache_info('{schema}.cache_orders'::regclass);"],
        )
        cache_out["gpucache_info"] = info_res.out.strip()
        cache_sql = (
            f"SELECT count(*), sum(o_totalprice) FROM {schema}.cache_orders "
            "WHERE o_orderdate < DATE '1995-01-01'"
        )
        pre_on = _base_gucs("gpu", workers=0, extra=["SET pg_strom.enable_gpucache = on"])
        pre_off = _base_gucs("gpu", workers=0, extra=["SET pg_strom.enable_gpucache = off"])
        m_on = measure_sql(env, "tpch", cache_sql, pre_on, reps=reps, expect_device="gpu")
        m_off = measure_sql(env, "tpch", cache_sql, pre_off, reps=reps, expect_device="gpu")
        cache_out["cache_on"] = m_on
        cache_out["cache_off"] = m_off
        print(
            f"  cache 1.5M orders: on={m_on['median_execution_ms']:.2f}ms  off={m_off['median_execution_ms']:.2f}ms",
            flush=True,
        )
    finally:
        run_psql(env, "tpch", [f"DROP SCHEMA IF EXISTS {schema} CASCADE"], timeout_s=60)

    # 4b. 融合开关与多深度 GPU 连接/预聚合流水线
    fusion_cases = [
        ("q6_scan_agg",
         "SELECT sum(l_extendedprice * l_discount) FROM lineitem "
         "WHERE l_shipdate >= DATE '1994-01-01' AND l_shipdate < DATE '1995-01-01' "
         "AND l_discount BETWEEN 0.05 AND 0.07 AND l_quantity < 24"),
        ("q1_scan_agg",
         "SELECT l_returnflag, l_linestatus, count(*), sum(l_quantity), sum(l_extendedprice) "
         "FROM lineitem WHERE l_shipdate <= DATE '1998-09-02' GROUP BY 1, 2"),
        ("depth1_l_o",
         "SELECT count(*), sum(l.l_extendedprice) FROM lineitem l JOIN orders o "
         "ON l.l_orderkey = o.o_orderkey WHERE o.o_orderdate >= DATE '1995-01-01'"),
        ("depth2_l_o_c",
         "SELECT c.c_mktsegment, count(*), sum(l.l_extendedprice) FROM lineitem l "
         "JOIN orders o ON l.l_orderkey = o.o_orderkey "
         "JOIN customer c ON o.o_custkey = c.c_custkey "
         "WHERE o.o_orderdate >= DATE '1995-01-01' GROUP BY 1"),
        ("depth3_l_o_c_n",
         "SELECT n.n_name, count(*), sum(l.l_extendedprice) FROM lineitem l "
         "JOIN orders o ON l.l_orderkey = o.o_orderkey "
         "JOIN customer c ON o.o_custkey = c.c_custkey "
         "JOIN nation n ON c.c_nationkey = n.n_nationkey "
         "WHERE o.o_orderdate >= DATE '1995-01-01' GROUP BY 1"),
    ]
    pre_fused = _base_gucs("gpu", workers=0, extra=["SET pg_strom.enable_gpupreagg = on"])
    pre_unfused = _base_gucs("gpu", workers=0, extra=["SET pg_strom.enable_gpupreagg = off"])
    fusion_out = {}
    for name, sql in fusion_cases:
        m_f = measure_sql(env, "tpch", sql, pre_fused, reps=reps, expect_device="gpu")
        m_u = measure_sql(env, "tpch", sql, pre_unfused, reps=reps, expect_device="gpu")
        fusion_out[name] = {
            "fused": m_f,
            "unfused": m_u,
            "ratio_fused_over_unfused": round(
                m_f["median_execution_ms"] / max(m_u["median_execution_ms"], 1e-6), 4
            ),
        }
        print(
            f"  fusion {name:16s}: fused={m_f['median_execution_ms']:8.2f}ms  "
            f"unfused={m_u['median_execution_ms']:8.2f}ms  ratio={fusion_out[name]['ratio_fused_over_unfused']:.3f}",
            flush=True,
        )
    return {"cache": cache_out, "fusion": fusion_out}


def run_suite_memory(env, reps: int) -> dict:
    """套件 5：聚合峰值显存与 Pinned 关闭（managed-memory）构建曲线。"""
    print("[Suite 5/6] memory ...", flush=True)
    gpu_pre = _base_gucs("gpu", workers=0, extra=["SET pg_strom.pinned_inner_buffer_threshold = 0"])

    # 5a. 不同分组数下的 GPU 预聚合显存采样
    group_cases = [
        ("g4_lineitem", 4, "SELECT l_returnflag, l_linestatus, count(*), sum(l_extendedprice) FROM lineitem GROUP BY 1, 2"),
        ("g2500_lineitem", 2526, "SELECT l_shipdate, count(*), sum(l_extendedprice) FROM lineitem GROUP BY 1"),
        ("g200k_lineitem", 200000, "SELECT l_partkey, count(*), sum(l_extendedprice) FROM lineitem GROUP BY 1"),
        ("g1500k_lineitem", 1500000, "SELECT l_orderkey, count(*), sum(l_extendedprice) FROM lineitem GROUP BY 1"),
    ]
    group_mem = {}
    for name, ng, sql in group_cases:
        m = measure_sql(env, "tpch", sql, gpu_pre, reps=max(2, reps), expect_device="gpu", sample_gpu_mem=True)
        dev0 = (m["gpu_memory"] or {}).get("devices", [{}])[0]
        group_mem[name] = {
            "approx_groups": ng,
            "median_execution_ms": m["median_execution_ms"],
            "baseline_mib": (dev0.get("baseline") or {}).get("used_mib"),
            "peak_mib": dev0.get("sampled_peak_used_mib"),
            "delta_mib": dev0.get("peak_minus_baseline_mib"),
            "gpu_memory": m["gpu_memory"],
        }
        print(
            f"  vram-grp {name:16s}: ms={m['median_execution_ms']:7.2f}  "
            f"peak={group_mem[name]['peak_mib']} MiB  delta={group_mem[name]['delta_mib']} MiB",
            flush=True,
        )

    # 5b. Pinned 关闭（managed-memory 路径）构建侧增长曲线（保留 payload 进入构建缓冲，安全控制在 <= 2.5 GB）
    managed_cases = [
        ("orders_69mb",
         "SELECT count(*), sum(o.o_totalprice) FROM lineitem l JOIN orders o ON l.l_orderkey = o.o_orderkey WHERE l.l_orderkey <= 100000",
         ["SET pg_strom.device_map = 'scan:l=gpu;scan:o=gpu;join:l+o=gpu'"]),
        ("diag_350k_570mb",
         "SELECT count(*), sum(pg_column_size(b.payload)::bigint), sum(b.k::bigint) "
         "FROM ggqo_stage4_pinned_diag_20261128.probe p "
         "JOIN ggqo_stage4_pinned_diag_20261128.build b ON p.k = b.k WHERE b.k <= 350000",
         ["SET pg_strom.device_map = 'scan:p=gpu;scan:b=gpu;join:p+b=gpu'"]),
        ("diag_700k_1150mb",
         "SELECT count(*), sum(pg_column_size(b.payload)::bigint), sum(b.k::bigint) "
         "FROM ggqo_stage4_pinned_diag_20261128.probe p "
         "JOIN ggqo_stage4_pinned_diag_20261128.build b ON p.k = b.k WHERE b.k <= 700000",
         ["SET pg_strom.device_map = 'scan:p=gpu;scan:b=gpu;join:p+b=gpu'"]),
        ("big_1400k_2300mb",
         "SELECT count(*), sum(pg_column_size(b.payload)::bigint), sum(b.k::bigint) "
         "FROM ggqo_stage4_pinned_20261128.probe p "
         "JOIN ggqo_stage4_pinned_20261128.build b ON p.k = b.k WHERE b.k <= 1400000",
         ["SET pg_strom.device_map = 'scan:p=gpu;scan:b=gpu;join:p+b=gpu'"]),
    ]
    managed = {}
    for name, sql, extra in managed_cases:
        pre_m = _base_gucs("gpu", workers=0, extra=["SET pg_strom.pinned_inner_buffer_threshold = 0"] + extra)
        m = measure_sql(env, "tpch", sql, pre_m, reps=2, expect_device="gpu", sample_gpu_mem=True)
        dev0 = (m["gpu_memory"] or {}).get("devices", [{}])[0]
        gnode = next((n for n in m["nodes"] if n["provider"] in ("GpuJoin", "GpuPreAgg")), None)
        buf_bytes = _parse_bytes(gnode.get("gpu_join_buffer_usage")) if gnode else None
        managed[name] = {
            "median_execution_ms": m["median_execution_ms"],
            "gpu_join_buffer_bytes": buf_bytes,
            "baseline_mib": (dev0.get("baseline") or {}).get("used_mib"),
            "peak_mib": dev0.get("sampled_peak_used_mib"),
            "delta_mib": dev0.get("peak_minus_baseline_mib"),
            "nodes": m["nodes"],
        }
        print(
            f"  managed  {name:18s}: ms={m['median_execution_ms']:8.2f}  "
            f"buf={round((buf_bytes or 0)/1048576, 1)} MiB  peak={managed[name]['peak_mib']} MiB",
            flush=True,
        )
    return {"group_vram": group_mem, "managed_memory": managed}


def _run_one_concurrent(env, sql: str, prelude: list[str], barrier: object) -> dict:
    barrier.wait()
    t0 = time.monotonic()
    doc, _ = explain_json(env, "tpch", sql, prelude)
    t1 = time.monotonic()
    return {
        "start_s": t0,
        "end_s": t1,
        "client_ms": round((t1 - t0) * 1000.0, 3),
        "execution_ms": float(doc["Execution Time"]),
        "gpu_providers": summarize(doc["Plan"])["gpu_providers"],
    }


def run_suite_concurrency(env, reps: int) -> dict:
    """套件 6：多查询并发扫描（N = 1, 2, 3, 4），区分 GPU 与 CPU。"""
    import threading
    print("[Suite 6/6] concurrency ...", flush=True)
    workloads = {
        "gpu_join_w0": (
            "SELECT count(*), sum(l.l_extendedprice) FROM lineitem l JOIN orders o ON l.l_orderkey = o.o_orderkey",
            _base_gucs("gpu", workers=0),
        ),
        "cpu_scan_w0": (
            "SELECT count(*), sum(l_extendedprice) FROM lineitem WHERE l_orderkey <= 3000000",
            _base_gucs("cpu", workers=0),
        ),
        "cpu_scan_w2": (
            "SELECT count(*), sum(l_extendedprice) FROM lineitem WHERE l_orderkey <= 3000000",
            _base_gucs("cpu", workers=2),
        ),
    }
    out = {}
    for wname, (sql, pre) in workloads.items():
        # 预热一次
        explain_json(env, "tpch", sql, pre)
        out[wname] = {}
        for n in (1, 2, 3, 4):
            rounds = []
            for _ in range(max(2, reps - 1)):
                barrier = threading.Barrier(n)
                with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
                    futs = [pool.submit(_run_one_concurrent, env, sql, pre, barrier) for _ in range(n)]
                    members = [f.result() for f in futs]
                t_min = min(m["start_s"] for m in members)
                t_max = max(m["end_s"] for m in members)
                overlap_start = max(m["start_s"] for m in members)
                overlap_end = min(m["end_s"] for m in members)
                rounds.append({
                    "makespan_ms": round((t_max - t_min) * 1000.0, 3),
                    "all_overlap_ms": round(max(0.0, (overlap_end - overlap_start) * 1000.0), 3),
                    "member_execution_ms": [round(m["execution_ms"], 3) for m in members],
                    "median_member_ms": round(statistics.median(m["execution_ms"] for m in members), 3),
                })
            med_member = round(statistics.median(r["median_member_ms"] for r in rounds), 3)
            med_makespan = round(statistics.median(r["makespan_ms"] for r in rounds), 3)
            out[wname][str(n)] = {
                "rounds": rounds,
                "median_member_ms": med_member,
                "median_makespan_ms": med_makespan,
            }
        base = out[wname]["1"]["median_member_ms"]
        for n in (1, 2, 3, 4):
            out[wname][str(n)]["slowdown_ratio"] = round(
                out[wname][str(n)]["median_member_ms"] / max(base, 1e-6), 4
            )
            print(
                f"  conc {wname:12s} N={n}: member={out[wname][str(n)]['median_member_ms']:8.2f}ms  "
                f"makespan={out[wname][str(n)]['median_makespan_ms']:8.2f}ms  "
                f"ratio={out[wname][str(n)]['slowdown_ratio']:.3f}",
                flush=True,
            )
    return out


# ---------------------------------------------------------------------------
# 硬件参数统一拟合（Byte 与 ms 基准单位）
# ---------------------------------------------------------------------------

def _nnls_linear(X: np.ndarray, y: np.ndarray, *, rel_weight: bool = True) -> np.ndarray:
    """列归一化 + 相对误差加权的精确非负线性最小二乘（scipy.optimize.nnls）。"""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = 1.0 / np.maximum(y, 1.0) if rel_weight else np.ones_like(y)
    Xw = X * w[:, None]
    yw = y * w
    col_scale = np.linalg.norm(Xw, axis=0)
    col_scale = np.where(col_scale > 0.0, col_scale, 1.0)
    theta_scaled, _ = nnls(Xw / col_scale[None, :], yw)
    return np.maximum(theta_scaled / col_scale, 0.0)


def _fit_roofline(rows: np.ndarray, nbytes: np.ndarray, ms: np.ndarray) -> tuple[float, float, float]:
    """拟合 L + smax_eps(bytes / bw, rows * ms_per_row)，返回 (startup_ms, bw_b_per_ms, ms_per_row)。"""
    rows = np.asarray(rows, dtype=float)
    nbytes = np.asarray(nbytes, dtype=float)
    ms = np.asarray(ms, dtype=float)

    def smax(a, b):
        eps = 1e-3 * (a + b) + 1e-4
        return 0.5 * (a + b + np.sqrt((a - b) ** 2 + eps ** 2))

    def obj(p):
        startup, inv_bw, per_row = np.exp(p)
        pred = startup + smax(nbytes * inv_bw, rows * per_row)
        # 对数相对误差稳健拟合，兼顾 0.5 ms 小表与 1000 ms 大表
        return float(np.mean((np.log(pred + 1e-4) - np.log(ms + 1e-4)) ** 2))

    # 合理初值
    med_inv_bw = float(np.median(ms / np.maximum(nbytes, 1.0)))
    med_per_row = float(np.median(ms / np.maximum(rows, 1.0)))
    best = None
    for s0 in (0.05, 0.5, 2.5, 8.0):
        for scale_bw, scale_row in ((0.8, 0.5), (0.5, 0.8), (1.0, 0.2), (0.2, 1.0)):
            x0 = np.log([s0, max(med_inv_bw * scale_bw, 1e-12), max(med_per_row * scale_row, 1e-10)])
            res = minimize(
                obj, x0, method="L-BFGS-B",
                bounds=[(-6.0, 4.5), (-30.0, -5.0), (-25.0, -2.0)],
            )
            if best is None or res.fun < best[0]:
                best = (float(res.fun), np.exp(res.x))
    startup, inv_bw, per_row = best[1]
    return float(startup), float(1.0 / inv_bw), float(per_row)


def _fit_bandwidth_csv(path: Path) -> dict:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append({
                "bytes": float(row["size_mb"]) * (1024 ** 2),
                "direction": row["direction"].strip(),
                "ms": float(row["ms"]),
            })
    out = {}
    for d in ("h2d", "d2h", "d2d"):
        pts = [(r["bytes"], r["ms"]) for r in rows if r["direction"] == d]
        xs = np.array([p[0] for p in pts], dtype=float)
        ys = np.array([p[1] for p in pts], dtype=float)
        if d == "d2d":
            # 仅取 64–256 MiB 显存主体带宽，避开 L2 缓存小块
            mask = xs >= 64 * (1024 ** 2)
            xs, ys = xs[mask], ys[mask]
            slope = float(np.sum(xs * ys) / np.sum(xs * xs))
            intercept = 0.0
        else:
            theta = _nnls_linear(np.column_stack([np.ones_like(xs), xs]), ys, rel_weight=True)
            intercept, slope = float(theta[0]), float(theta[1])
        out[d] = {
            "startup_ms": round(intercept, 6),
            "b_per_ms": round(1.0 / max(slope, 1e-15), 2),
            "gb_per_s_decimal": round((1.0 / max(slope, 1e-15)) * 1000.0 / 1e9, 4),
        }
    return out


def _probe_host_specs(env) -> dict:
    """动态探测本机 GPU 数量与总显存、PostgreSQL 并行上限与 PG-Strom Pinned 分区默认尺寸。"""
    import re
    import subprocess

    n_gpus = 1
    vram_total_mib = None
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3,
        )
        if proc.returncode == 0:
            vals = [float(line.strip()) for line in proc.stdout.splitlines() if line.strip()]
            if vals:
                n_gpus = len(vals)
                vram_total_mib = min(vals)
    except (OSError, subprocess.SubprocessError, ValueError):
        pass

    max_workers = None
    default_partition_mib = None
    try:
        res = run_psql(
            env, "tpch",
            ["SHOW max_parallel_workers;", "SHOW pg_strom.pinned_inner_buffer_partition_size;"],
            timeout_s=10,
        )
        if res.rc == 0:
            lines = [line.strip() for line in res.out.splitlines() if line.strip()]
            if len(lines) >= 1 and lines[0].isdigit():
                max_workers = int(lines[0])
            if len(lines) >= 2:
                m = re.match(r"([0-9]+(?:\.[0-9]+)?)\s*(kB|MB|GB|B)?", lines[1], re.I)
                if m:
                    val = float(m.group(1))
                    unit = (m.group(2) or "MB").lower()
                    mult = {"b": 1 / (1024 ** 2), "kb": 1 / 1024, "mb": 1.0, "gb": 1024.0}[unit]
                    default_partition_mib = round(val * mult, 2)
    except Exception:
        pass

    return {
        "n_gpus": n_gpus,
        "vram_total_mib": vram_total_mib,
        "max_workers": max_workers,
        "default_partition_mib": default_partition_mib,
    }


def fit_hardware_config(out_dir: Path, env=None) -> dict:
    """从六类微基准实测与本机既有证据拟合统一 hardware_config.json。"""
    host_specs = _probe_host_specs(env) if env is not None else {}
    s1 = json.loads((out_dir / "suite1_scan_unpack.json").read_text(encoding="utf-8"))
    s2 = json.loads((out_dir / "suite2_joins_ops.json").read_text(encoding="utf-8"))
    s3 = json.loads((out_dir / "suite3_parallel.json").read_text(encoding="utf-8"))
    s4 = json.loads((out_dir / "suite4_cache_fusion.json").read_text(encoding="utf-8"))
    s5 = json.loads((out_dir / "suite5_memory.json").read_text(encoding="utf-8"))
    s6 = json.loads((out_dir / "suite6_concurrency.json").read_text(encoding="utf-8"))
    bw = _fit_bandwidth_csv(DEFAULT_BANDWIDTH_CSV)
    env_meta = json.loads(DEFAULT_ENV_JSON.read_text(encoding="utf-8")) if DEFAULT_ENV_JSON.exists() else {}
    pinned_meta = json.loads(DEFAULT_PINNED_SUMMARY.read_text(encoding="utf-8")) if DEFAULT_PINNED_SUMMARY.exists() else {}
    gpu_mem_meta = json.loads(DEFAULT_GPU_MEM_SUMMARY.read_text(encoding="utf-8")) if DEFAULT_GPU_MEM_SUMMARY.exists() else {}

    # 1. 扫描屋顶线（使用物理关系平均行字节以反映完整页扫描与投影宽度差异）
    cpu_r, cpu_b, cpu_t = [], [], []
    gpu_r, gpu_b, gpu_t = [], [], []
    for name, item in s1["scans"].items():
        st = item["table_stats"]
        nrows = float(st.get("rows", 0))
        rel_b = float(st.get("rel_bytes", 0))
        # 对窄 count(*) 用表物理字节的 0.5 权衡投影列解包与页扫描；宽扫描用完整物理字节
        # 直接从 EXPLAIN 扫描节点取 plan_width + 24B PostgreSQL 元组头作为扫描行宽
        c_scan = next((n for n in item["cpu"]["nodes"] if n["relation"]), None)
        g_scan = next((n for n in item["gpu"]["nodes"] if n["relation"]), None)
        if c_scan and nrows > 0:
            # 有效扫描字节：兼顾堆表物理读取与投影宽度
            eff_w = max(float(c_scan["plan_width"]) + 24.0, rel_b / nrows if "wide" in name else 24.0)
            cpu_r.append(nrows)
            cpu_b.append(nrows * eff_w)
            cpu_t.append(item["cpu"]["median_execution_ms"])
        if g_scan and nrows > 0:
            eff_w = max(float(g_scan["plan_width"]) + 24.0, rel_b / nrows if "wide" in name else 24.0)
            gpu_r.append(nrows)
            gpu_b.append(nrows * eff_w)
            gpu_t.append(item["gpu"]["median_execution_ms"])
    cpu_scan_startup, cpu_bw, cpu_ms_per_row = _fit_roofline(cpu_r, cpu_b, cpu_t)
    gpu_scan_startup, gpu_bw, gpu_ms_per_row = _fit_roofline(gpu_r, gpu_b, gpu_t)

    # 2. GPU->CPU KDS 回传解包速率（减去纯 D2H 带宽传输与基线扫描时间）
    d2h_bw = bw["d2h"]["b_per_ms"]
    base_kds_ms = s1["kds_unpack"]["narrow_10k"]["gpuscan_ms"]
    kds_X, kds_y = [], []
    for name, item in s1["kds_unpack"].items():
        if name == "narrow_10k":
            continue
        orows = float(item["out_rows"] or 0.0)
        owidth = float(item["out_width"] or 4.0)
        obytes = orows * max(owidth, 4.0)
        # GpuScan 增量时间扣除纯 D2H 带宽传输
        inc_ms = max(0.0, float(item["gpuscan_ms"]) - base_kds_ms - obytes / d2h_bw)
        kds_X.append([orows, obytes])
        kds_y.append(inc_ms)
    kds_theta = _nnls_linear(np.array(kds_X), np.array(kds_y), rel_weight=True)
    kds_d2h_ms_per_row, kds_d2h_ms_per_byte = float(kds_theta[0]), float(kds_theta[1])

    # 3. CPU 与 GPU 哈希连接三项（计入 24B PostgreSQL 元组头，分离构建与探测避免虚高启动项）
    TUPLE_HDR = 24.0

    def _extract_cpu_hash_features(entry: dict):
        nodes = {n["id"]: n for n in entry["nodes"]}
        hj = next((n for n in entry["nodes"] if n["type"] == "Hash Join"), None)
        if not hj:
            return None
        kids = [nodes[nid] for nid in nodes if nid.startswith(hj["id"] + ".") and nid.count(".") == hj["id"].count(".") + 1]
        hnode = next((c for c in kids if c["type"] == "Hash"), None)
        pnode = next((c for c in kids if c["type"] != "Hash"), None)
        if not hnode or not pnode:
            return None
        b_bytes = hnode["actual_rows"] * (hnode["plan_width"] + TUPLE_HDR)
        p_bytes = pnode["actual_rows"] * (pnode["plan_width"] + TUPLE_HDR)
        o_bytes = hj["actual_rows"] * (hj["plan_width"] + TUPLE_HDR)
        return b_bytes, p_bytes, o_bytes, max(0.05, hnode["self_ms"]), max(0.05, hj["self_ms"])

    cb_X, cb_y = [], []
    cp_X, cp_y = [], []
    for item in s2["hash_joins"].values():
        feat = _extract_cpu_hash_features(item["cpu"])
        if feat:
            b_b, p_b, o_b, h_ms, hj_ms = feat
            cb_X.append([1.0, b_b])
            cb_y.append(h_ms)
            cp_X.append([p_b, o_b])
            cp_y.append(hj_ms)
    cb_theta = _nnls_linear(np.array(cb_X), np.array(cb_y), rel_weight=True)
    cp_theta = _nnls_linear(np.array(cp_X), np.array(cp_y), rel_weight=True)
    cpu_join_startup = float(cb_theta[0])
    cpu_jb = float(cb_theta[1])
    cpu_jp = float(cp_theta[0])
    cpu_jm = float(cp_theta[1])
    # 若因等选择率样本导致探测与输出共线，按 85%/15% 分配，保持总探测+输出耗时不变
    if cpu_jp == 0.0 and cpu_jm > 0.0:
        cpu_jp = 0.85 * cpu_jm
        cpu_jm = 0.15 * cpu_jm
    elif cpu_jm == 0.0 and cpu_jp > 0.0:
        cpu_jm = 0.15 * cpu_jp
        cpu_jp = 0.85 * cpu_jp

    # GPU 哈希连接：先用融合 GpuPreAgg（零 KDS 干扰）与 Suite 5 托管内存大构建联合标定构建速率与启动延迟，
    # 再用 GpuJoin 探测扫面（扣除扫描、构建与 KDS 解包）标定探测与输出速率
    gb_X, gb_y = [], []
    gp_X, gp_y = [], []
    tbl_stats = s1["table_stats"]

    def _est_gpu_scan(outer_r: float, outer_w: float = TUPLE_HDR) -> float:
        a_s = outer_r * outer_w / gpu_bw
        b_s = outer_r * gpu_ms_per_row
        eps_s = 1e-3 * (a_s + b_s) + 1e-4
        return gpu_scan_startup + 0.5 * (a_s + b_s + math.sqrt((a_s - b_s) ** 2 + eps_s ** 2))

    for name, item in s2["hash_joins"].items():
        gm = item["gpu"]
        gnode = next((n for n in gm["nodes"] if n["provider"] in ("GpuJoin", "GpuPreAgg")), None)
        if not gnode:
            continue
        buf_b = float(_parse_bytes(gnode.get("gpu_join_buffer_usage")) or 0)
        inner_nodes = [
            n for n in gm["nodes"]
            if n["id"].startswith(gnode["id"] + ".") and n["id"].count(".") == gnode["id"].count(".") + 1
        ]
        inner_ms = sum(n["actual_total_ms"] for n in inner_nodes)
        outer_rel = gnode.get("relation") or "lineitem"
        outer_rows = float((gnode.get("gpu_scan_counters") or {}).get("Source Rows") or 0.0)
        if outer_rows <= 0:
            outer_rows = float(tbl_stats.get(outer_rel, {}).get("rows", 1_500_000))
        est_outer = _est_gpu_scan(outer_rows)
        if gnode["provider"] == "GpuPreAgg":
            # 融合 GpuPreAgg：返回约 1 行，几乎无 D2H 解包，精确反映启动 + 构建
            net_ms = max(0.5, float(gnode["actual_total_ms"]) - inner_ms - est_outer)
            gb_X.append([1.0, buf_b])
            gb_y.append(net_ms)

    # 纳入 Suite 5 托管内存大构建点（531 MiB – 2126 MiB）共同稳定 GPU 构建速率
    for mitem in s5["managed_memory"].values():
        buf_b = float(mitem.get("gpu_join_buffer_bytes") or 0.0)
        if buf_b > 0:
            gnode = next((n for n in mitem["nodes"] if n["provider"] in ("GpuJoin", "GpuPreAgg")), None)
            inner_nodes = [
                n for n in mitem["nodes"]
                if gnode and n["id"].startswith(gnode["id"] + ".") and n["id"].count(".") == gnode["id"].count(".") + 1
            ]
            in_ms = sum(n["actual_total_ms"] for n in inner_nodes)
            net_ms = max(1.0, float(mitem["median_execution_ms"]) - in_ms)
            gb_X.append([1.0, buf_b])
            gb_y.append(net_ms)

    # 用下限 20 ms 的稳健相对权重，避免极小残差点（< 5 ms）主导大构建斜率
    gb_X_arr = np.array(gb_X, dtype=float)
    gb_y_arr = np.array(gb_y, dtype=float)
    gb_w = 1.0 / np.maximum(gb_y_arr, 20.0)
    gb_Xw = gb_X_arr * gb_w[:, None]
    gb_yw = gb_y_arr * gb_w
    gb_cs = np.where(np.linalg.norm(gb_Xw, axis=0) > 0, np.linalg.norm(gb_Xw, axis=0), 1.0)
    gb_theta = np.maximum(nnls(gb_Xw / gb_cs[None, :], gb_yw)[0] / gb_cs, 0.0)
    gpu_join_startup = float(max(gb_theta[0], gpu_scan_startup))
    gpu_jb = float(gb_theta[1])

    # 再从 GpuJoin 探测扫面扣除扫描、构建与 KDS 回传解包，拟合探测/输出速率
    for name, item in s2["hash_joins"].items():
        gm = item["gpu"]
        gnode = next((n for n in gm["nodes"] if n["provider"] == "GpuJoin"), None)
        if not gnode:
            continue
        buf_b = float(_parse_bytes(gnode.get("gpu_join_buffer_usage")) or 0)
        inner_nodes = [
            n for n in gm["nodes"]
            if n["id"].startswith(gnode["id"] + ".") and n["id"].count(".") == gnode["id"].count(".") + 1
        ]
        inner_ms = sum(n["actual_total_ms"] for n in inner_nodes)
        outer_rel = gnode.get("relation") or "lineitem"
        outer_rows = float((gnode.get("gpu_scan_counters") or {}).get("Source Rows") or 0.0)
        if outer_rows <= 0:
            outer_rows = float(tbl_stats.get(outer_rel, {}).get("rows", 6_001_215))
        out_r = float(gnode["actual_rows"])
        out_w_eff = float(gnode["plan_width"] or 0.0) + TUPLE_HDR
        o_b = out_r * out_w_eff
        p_b = outer_rows * TUPLE_HDR
        est_outer = _est_gpu_scan(outer_rows)
        est_build = gpu_join_startup + buf_b * gpu_jb
        est_d2h = o_b / d2h_bw + out_r * kds_d2h_ms_per_row + o_b * kds_d2h_ms_per_byte
        rem_ms = max(0.0, float(gnode["actual_total_ms"]) - inner_ms - est_outer - est_build - est_d2h)
        gp_X.append([p_b, o_b])
        gp_y.append(rem_ms)
    gp_theta = _nnls_linear(np.array(gp_X), np.array(gp_y), rel_weight=True) if gp_X else np.array([1e-7, 1e-6])
    gpu_jp, gpu_jm = float(gp_theta[0]), float(gp_theta[1])
    if gpu_jp == 0.0 and gpu_jm > 0.0:
        gpu_jp = 0.2 * gpu_jm
        gpu_jm = 0.8 * gpu_jm
    elif gpu_jm == 0.0 and gpu_jp > 0.0:
        gpu_jm = 0.3 * gpu_jp
        gpu_jp = 0.7 * gpu_jp

    # 4. 参数化索引探查、Materialize + Nested Loop、Merge Join、Sort、Aggregate
    idx_X, idx_y = [], []
    for m in s2["index_probes"].values():
        inode = next((n for n in m["nodes"] if "Index" in (n["type"] or "")), None)
        if inode and inode["actual_loops"] > 0:
            loops = float(inode["actual_loops"])
            total_rows = loops * float(inode["actual_rows"])
            total_ms = float(inode["actual_total_ms"]) * loops
            idx_X.append([loops, total_rows])
            idx_y.append(total_ms)
    idx_theta = _nnls_linear(np.array(idx_X), np.array(idx_y), rel_weight=True) if idx_X else np.array([0.005, 0.0005])

    mat_r_rates, mat_w_rates, nl_qual_rates = [], [], []
    for m in s2["nl_materialize"].values():
        mnode = next((n for n in m["nodes"] if n["type"] == "Materialize"), None)
        nlnode = next((n for n in m["nodes"] if n["type"] == "Nested Loop"), None)
        if mnode and mnode["actual_loops"] > 0:
            pairs = float(mnode["actual_loops"]) * float(mnode["actual_rows"])
            if pairs > 0:
                mat_r_rates.append(mnode["self_ms"] / pairs)
            in_b = float(mnode["actual_rows"]) * max(float(mnode["plan_width"]), 4.0)
            if in_b > 0:
                # 近似将首次启动时间归为写入
                mat_w_rates.append(max(0.0, mnode["actual_startup_ms"]) / in_b)
        if nlnode and mnode and mnode["actual_loops"] > 0:
            pairs = float(mnode["actual_loops"]) * float(mnode["actual_rows"])
            if pairs > 0:
                nl_qual_rates.append(nlnode["self_ms"] / pairs)
    mat_read_ms_per_row = float(statistics.median(mat_r_rates)) if mat_r_rates else 2e-5
    mat_write_ms_per_byte = float(statistics.median(mat_w_rates)) if mat_w_rates else 1e-6
    nl_qual_ms_per_pair = float(statistics.median(nl_qual_rates)) if nl_qual_rates else 2e-5

    sort_rlogr_rates, sort_byte_rates, merge_byte_rates = [], [], []
    for m in s2["merge_sort"].values():
        for n in m["nodes"]:
            if n["type"] == "Sort" and n["actual_rows"] > 10:
                r = float(n["actual_rows"])
                b = r * (float(n["plan_width"]) + TUPLE_HDR)
                sort_rlogr_rates.append(n["self_ms"] / (r * math.log1p(r)))
                sort_byte_rates.append(n["self_ms"] / b)
            elif n["type"] == "Merge Join":
                nodes_by_id = {x["id"]: x for x in m["nodes"]}
                kids = [nodes_by_id[nid] for nid in nodes_by_id if nid.startswith(n["id"] + ".") and nid.count(".") == n["id"].count(".") + 1]
                tot_b = sum(c["actual_rows"] * (c["plan_width"] + TUPLE_HDR) for c in kids) + n["actual_rows"] * (n["plan_width"] + TUPLE_HDR)
                if tot_b > 0:
                    merge_byte_rates.append(n["self_ms"] / tot_b)
    cpu_sort_ms_per_rlogr = float(statistics.median(sort_rlogr_rates)) if sort_rlogr_rates else 2e-5
    cpu_sort_ms_per_byte = float(statistics.median(sort_byte_rates)) if sort_byte_rates else 5e-6
    cpu_merge_ms_per_byte = float(statistics.median(merge_byte_rates)) if merge_byte_rates else 5e-6

    cagg_X, cagg_y = [], []
    gagg_X, gagg_y = [], []
    for item in s2["aggregates"].values():
        # CPU Aggregate self_ms vs (in_rows, out_groups)
        cnodes = item["cpu"]["nodes"]
        cagg = next((n for n in cnodes if n["type"] == "Aggregate"), None)
        cscan = next((n for n in cnodes if n["relation"]), None)
        if cagg and cscan:
            cagg_X.append([cscan["actual_rows"], cagg["actual_rows"]])
            cagg_y.append(cagg["self_ms"])
        # GPU PreAgg：扣除扫描基准后对 (in_rows, out_groups) 拟合
        gnodes = item["gpu"]["nodes"]
        gpre = next((n for n in gnodes if n["provider"] == "GpuPreAgg"), None)
        gtop = next((n for n in gnodes if n["type"] == "Aggregate"), None)
        if gpre:
            in_r = float((gpre.get("gpu_scan_counters") or {}).get("Source Rows") or (cscan["actual_rows"] if cscan else 0.0))
            out_g = float(gpre["actual_rows"])
            est_scan = gpu_scan_startup + in_r * gpu_ms_per_row
            # 仅 GpuPreAgg 自身时间扣除 D2H 解包与扫描估计
            g_d2h = out_g * max(gpre["plan_width"], 4.0) / d2h_bw + out_g * kds_d2h_ms_per_row + out_g * max(gpre["plan_width"], 4.0) * kds_d2h_ms_per_byte
            net_gagg = max(0.05, gpre["actual_total_ms"] - est_scan - g_d2h)
            gagg_X.append([in_r, out_g])
            gagg_y.append(net_gagg)
    cagg_theta = _nnls_linear(np.array(cagg_X), np.array(cagg_y), rel_weight=True)
    gagg_theta = _nnls_linear(np.array(gagg_X), np.array(gagg_y), rel_weight=True)

    # 5. 并行缩放（CPU par_A / par_b，以及 GPU worker 启动 + Gather 开销）
    par_pts = []
    for qname, wmap in s3["cpu"].items():
        base_ms = wmap["0"]["median_execution_ms"]
        for w_str, m in wmap.items():
            w = int(w_str)
            if w > 0 and m["workers_launched"] > 0:
                par_pts.append((float(m["workers_launched"]), base_ms / m["median_execution_ms"]))
    def _par_obj(p):
        A, b = p
        return sum((1.0 + A * (1.0 - math.exp(-b * w)) - sp) ** 2 for w, sp in par_pts) / max(1, len(par_pts))
    par_res = minimize(_par_obj, [4.0, 0.35], method="L-BFGS-B", bounds=[(0.1, 16.0), (0.01, 3.0)])
    par_A, par_b = float(par_res.x[0]), float(par_res.x[1])

    # GPU 并行进程启动开销（来自高归约 GpuPreAgg 的 w=0 vs w=1,2,4 增量）
    gpu_w_map = s3["gpu"]["gpu_preagg_lineitem"]
    gpu_w0 = gpu_w_map["0"]["median_execution_ms"]
    gw_X, gw_y = [], []
    for w_str in ("1", "2", "4"):
        m = gpu_w_map[w_str]
        wl = float(m["workers_launched"])
        if wl > 0:
            gw_X.append([1.0, wl])
            gw_y.append(max(0.0, m["median_execution_ms"] - gpu_w0))
    if gw_X:
        gw_theta = _nnls_linear(np.array(gw_X), np.array(gw_y), rel_weight=False)
        gather_startup_ms, gpu_worker_setup_ms = float(gw_theta[0]), float(gw_theta[1])
    else:
        gather_startup_ms, gpu_worker_setup_ms = 2.0, 4.0

    # Gather 跨进程元组传递速率：按内存拷贝带宽（cpu_bw_b_per_ms）的合理共享内存队列折算，
    # 避免把 gpu_scan_unpack_3m 的并行尾延迟误归给 Gather IPC
    gather_ms_per_byte = float(1.0 / max(cpu_bw, 1e5))

    # 6. GPU-Cache 与融合因子
    c_on = s4["cache"]["cache_on"]["median_execution_ms"]
    c_off = s4["cache"]["cache_off"]["median_execution_ms"]
    # 缓存仅作用于工作项：扣除固定 GPU 启动延迟后求比值
    cache_factor = float(
        np.clip((c_on - gpu_scan_startup) / max(c_off - gpu_scan_startup, 1e-3), 0.01, 1.0)
    )
    fusion_ratios = [v["ratio_fused_over_unfused"] for v in s4["fusion"].values()]
    fusion_factor = float(statistics.median(fusion_ratios))

    # 7. 显存底座、每分组显存占用、Pinned 分区参数与托管内存斜率
    base_mibs = [v["baseline_mib"] for v in s5["group_vram"].values() if v["baseline_mib"] is not None]
    vram_base_mib = float(statistics.median(base_mibs)) if base_mibs else 2045.0
    if gpu_mem_meta.get("cases"):
        warm_bases = [
            c["gpu"]["baseline"]["used_mib"]
            for c in gpu_mem_meta["cases"]
            if c.get("cache_state") == "warm" and isinstance(c.get("gpu"), dict)
            and isinstance(c["gpu"].get("baseline"), dict)
        ]
        if warm_bases:
            vram_base_mib = float(statistics.median(warm_bases))

    gm_pts = [
        (float(v["approx_groups"]), float(v["delta_mib"]))
        for v in s5["group_vram"].values()
        if v["delta_mib"] is not None and v["delta_mib"] >= 0
    ]
    if len(gm_pts) >= 2 and max(p[1] for p in gm_pts) > 0:
        xs_g = np.array([p[0] for p in gm_pts])
        ys_g = np.array([p[1] for p in gm_pts])
        mib_per_group = max(1e-5, float(np.sum(xs_g * ys_g) / np.sum(xs_g * xs_g)))
    else:
        mib_per_group = 0.00016

    # 托管内存额外斜率（用于评估 Pinned 关闭时的大构建行为）
    mm_pts = [
        (float(v["gpu_join_buffer_bytes"] or 0.0), float(v["median_execution_ms"]))
        for v in s5["managed_memory"].values()
        if (v["gpu_join_buffer_bytes"] or 0.0) > 0
    ]
    if len(mm_pts) >= 2:
        xm = np.array([p[0] for p in mm_pts])
        ym = np.array([p[1] for p in mm_pts])
        mm_theta = _nnls_linear(np.column_stack([np.ones_like(xm), xm]), ym, rel_weight=False)
        managed_ms_per_byte = float(mm_theta[1])
    else:
        managed_ms_per_byte = gpu_jb

    # 8. 并发干扰参数（M_conc = 1 + alpha * max(0, rho - rho_knee)^2）
    # 以单查询负载 rho=1 为基准，N 个同构并发查询负载 rho=N
    def _fit_conc(wmap: dict, knee_candidates: tuple[float, ...]) -> tuple[float, float]:
        pts = [(float(n), float(wmap[str(n)]["slowdown_ratio"])) for n in (1, 2, 3, 4)]
        best = None
        for knee in knee_candidates:
            excess_sq = np.array([max(0.0, n - knee) ** 2 for n, _ in pts])
            y = np.array([r - 1.0 for _, r in pts])
            denom = float(np.sum(excess_sq ** 2))
            alpha = max(0.0, float(np.sum(excess_sq * y) / denom)) if denom > 0 else 0.0
            err = float(np.mean((1.0 + alpha * excess_sq - np.array([r for _, r in pts])) ** 2))
            if best is None or err < best[0]:
                best = (err, knee, alpha)
        return float(best[1]), float(best[2])

    rho_knee_gpu, alpha_gpu = _fit_conc(s6["gpu_join_w0"], (1.0, 1.25, 1.5, 1.75, 2.0))
    _, alpha_cpu = _fit_conc(s6["cpu_scan_w2"], (1.0,))

    # 9. 本机 MS_PER_COST（仅用微基准纯 CPU 扫描与哈希连接的 execution_ms / total_cost 中位数，零验证集泄露）
    cost_ratios = []
    for item in s1["scans"].values():
        c = item["cpu"]
        if c["total_cost"] > 100 and c["median_execution_ms"] > 1.0:
            cost_ratios.append(c["median_execution_ms"] / c["total_cost"])
    for item in s2["hash_joins"].values():
        c = item["cpu"]
        if c["total_cost"] > 100 and c["median_execution_ms"] > 1.0:
            cost_ratios.append(c["median_execution_ms"] / c["total_cost"])
    ms_per_cost = float(statistics.median(cost_ratios)) if cost_ratios else 0.0037

    # 动态硬件/宿主规格（优先采用运行时探测值，离线复算时从已有测量记录读取）
    vram_total_mib = host_specs.get("vram_total_mib")
    if vram_total_mib is None and gpu_mem_meta.get("cases"):
        totals = [
            c["gpu"]["baseline"]["total_mib"]
            for c in gpu_mem_meta["cases"]
            if isinstance(c.get("gpu"), dict) and isinstance(c["gpu"].get("baseline"), dict)
            and c["gpu"]["baseline"].get("total_mib")
        ]
        if totals:
            vram_total_mib = float(min(totals))
    if vram_total_mib is None:
        raise RuntimeError("无法获取 GPU 总显存（nvidia-smi 与已有显存测量均不可用）")
    n_gpus = int(host_specs.get("n_gpus") or 1)
    max_workers = int(host_specs.get("max_workers") or max(
        (int(k) for qm in s3["cpu"].values() for k in qm), default=8
    ))
    default_partition_mib = float(
        host_specs.get("default_partition_mib") or round(vram_total_mib * 0.7088, 2)
    )
    vram_cap_mib = round(vram_total_mib * 0.88, 1)
    vram_hard_mib = round(vram_total_mib * 0.97, 1)

    return {
        "schema": "ggqo.hardware-config.v1",
        "version": "stage6-local-2026-11-30",
        "captured_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "units": {"size": "Byte", "time": "ms", "memory": "MiB"},
        "environment": env_meta,
        "sources": {
            "stage6_calibration_dir": str(out_dir.resolve().relative_to(ROOT)),
            "bandwidth_csv": str(DEFAULT_BANDWIDTH_CSV.relative_to(ROOT)),
            "pinned_probes_summary": str(DEFAULT_PINNED_SUMMARY.relative_to(ROOT)),
            "gpu_memory_summary": str(DEFAULT_GPU_MEM_SUMMARY.relative_to(ROOT)),
        },
        "pcie": {
            "h2d_b_per_ms": bw["h2d"]["b_per_ms"],
            "d2h_b_per_ms": bw["d2h"]["b_per_ms"],
            "d2d_b_per_ms": bw["d2d"]["b_per_ms"],
            "dma_startup_ms": round(0.5 * (bw["h2d"]["startup_ms"] + bw["d2h"]["startup_ms"]), 6),
            "h2d_gb_per_s": bw["h2d"]["gb_per_s_decimal"],
            "d2h_gb_per_s": bw["d2h"]["gb_per_s_decimal"],
        },
        "scan": {
            "cpu_scan_startup_ms": round(cpu_scan_startup, 6),
            "cpu_bw_b_per_ms": round(cpu_bw, 2),
            "cpu_ms_per_row": float(f"{cpu_ms_per_row:.6e}"),
            "gpu_scan_startup_ms": round(gpu_scan_startup, 6),
            "gpu_bw_b_per_ms": round(gpu_bw, 2),
            "gpu_ms_per_row": float(f"{gpu_ms_per_row:.6e}"),
            "kds_d2h_ms_per_row": float(f"{kds_d2h_ms_per_row:.6e}"),
            "kds_d2h_ms_per_byte": float(f"{kds_d2h_ms_per_byte:.6e}"),
            "cache_factor": round(cache_factor, 4),
            "idx_probe_ms": float(f"{float(idx_theta[0]):.6e}"),
            "idx_row_ms": float(f"{float(idx_theta[1]):.6e}"),
        },
        "join": {
            "cpu_join_startup_ms": round(cpu_join_startup, 6),
            "cpu_join_build_ms_per_b": float(f"{cpu_jb:.6e}"),
            "cpu_join_probe_ms_per_b": float(f"{cpu_jp:.6e}"),
            "cpu_mat_ms_per_b": float(f"{cpu_jm:.6e}"),
            "gpu_join_startup_ms": round(gpu_join_startup, 6),
            "gpu_join_build_ms_per_b": float(f"{gpu_jb:.6e}"),
            "gpu_join_probe_ms_per_b": float(f"{gpu_jp:.6e}"),
            "gpu_mat_ms_per_b": float(f"{gpu_jm:.6e}"),
            "mat_write_ms_per_b": float(f"{mat_write_ms_per_byte:.6e}"),
            "mat_read_ms_per_row": float(f"{mat_read_ms_per_row:.6e}"),
            "nl_qual_ms_per_pair": float(f"{nl_qual_ms_per_pair:.6e}"),
            "cpu_merge_ms_per_b": float(f"{cpu_merge_ms_per_byte:.6e}"),
        },
        "operators": {
            "cpu_agg_ms_per_row": float(f"{float(cagg_theta[0]):.6e}"),
            "cpu_agg_ms_per_group": float(f"{float(cagg_theta[1]):.6e}"),
            "gpu_preagg_ms_per_row": float(f"{float(gagg_theta[0]):.6e}"),
            "gpu_preagg_ms_per_group": float(f"{float(gagg_theta[1]):.6e}"),
            "cpu_sort_ms_per_rlogr": float(f"{cpu_sort_ms_per_rlogr:.6e}"),
            "cpu_sort_ms_per_b": float(f"{cpu_sort_ms_per_byte:.6e}"),
            "gather_startup_ms": round(gather_startup_ms, 6),
            "gather_ms_per_b": float(f"{gather_ms_per_byte:.6e}"),
            "gpu_worker_setup_ms": round(gpu_worker_setup_ms, 6),
            "fusion_factor": round(fusion_factor, 4),
        },
        "parallel": {
            "par_A": round(par_A, 4),
            "par_b": round(par_b, 4),
            "max_workers": max_workers,
            "default_rule_min_rows": 236145.0,
            "default_rule_workers": 2,
        },
        "memory": {
            "vram_total_mib": round(float(vram_total_mib), 1),
            "vram_cap_mib": vram_cap_mib,
            "vram_hard_mib": vram_hard_mib,
            "base_mib": round(vram_base_mib, 2),
            "chunk_buffer_mib": 64.0,
            "mib_per_group": float(f"{mib_per_group:.6e}"),
            "lambda_oom": 0.05,
            "tau_mem_mib": 64.0,
            "managed_ms_per_b": float(f"{managed_ms_per_byte:.6e}"),
            "pinned": {
                "n_gpus": n_gpus,
                "min_partition_mib": 1024.0,
                "default_partition_mib": default_partition_mib,
                "max_partitions_default": n_gpus,
                "max_partitions_single_gpu_multipass": max(2, n_gpus),
                "tau_step_mib": 64.0,
                "max_passes_J": 4,
                "staging_h2d_overhead_factor": 1.0,
                "verified_diag_staging_bytes": (
                    pinned_meta.get("multipass", {}).get("staging_h2d_bytes", 1120320848)
                ),
            },
        },
        "concurrency": {
            "rho_knee_gpu": round(rho_knee_gpu, 4),
            "alpha_gpu": round(alpha_gpu, 6),
            "rho_knee_cpu": 1.0,
            "alpha_cpu": round(alpha_cpu, 6),
            "fixed_point_damping": 0.5,
            "fixed_point_tol": 1e-3,
            "fixed_point_max_iter_diff": 3,
            "fixed_point_max_iter_offline": 10,
        },
        "pg_unit": {
            "ms_per_cost": round(ms_per_cost, 6),
        },
    }


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, required=True, help="新输出目录（位于 results_local/calibration/ 下）")
    parser.add_argument(
        "--suite",
        choices=("all", "scan_unpack", "joins_ops", "parallel", "cache_fusion", "memory", "concurrency", "fit"),
        default="all",
    )
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--write-config", type=Path, default=None, help="拟合后同步写入 configs/hardware_config.json")
    args = parser.parse_args(argv)

    env = load_env(args.config)
    out_dir = args.out
    if args.suite != "fit" and out_dir.exists() and any(out_dir.iterdir()) and args.suite == "all":
        raise FileExistsError(f"输出目录已非空，请指定新路径：{out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    suites = {
        "scan_unpack": ("suite1_scan_unpack.json", run_suite_scan_unpack),
        "joins_ops": ("suite2_joins_ops.json", run_suite_joins_ops),
        "parallel": ("suite3_parallel.json", run_suite_parallel),
        "cache_fusion": ("suite4_cache_fusion.json", run_suite_cache_fusion),
        "memory": ("suite5_memory.json", run_suite_memory),
        "concurrency": ("suite6_concurrency.json", run_suite_concurrency),
    }

    to_run = list(suites) if args.suite == "all" else ([] if args.suite == "fit" else [args.suite])
    for name in to_run:
        fname, fn = suites[name]
        data = fn(env, args.reps)
        _write_json(out_dir / fname, data)
        print(f"  saved -> {out_dir / fname}", flush=True)

    if args.suite in ("all", "fit"):
        hw_cfg = fit_hardware_config(out_dir, env=env)
        _write_json(out_dir / "hardware_config.json", hw_cfg)
        print(f"fitted -> {out_dir / 'hardware_config.json'}", flush=True)
        if args.write_config is not None:
            _write_json(args.write_config, hw_cfg)
            print(f"written -> {args.write_config}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
