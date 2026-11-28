#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：单算子微基准（扫描与连接）。"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import guc_prelude, load_env  # noqa: E402
from ggqo.db import explain_json, run_psql  # noqa: E402
from ggqo.labels import plan_fallback_rows  # noqa: E402
from ggqo.plan import device, is_join, provider, walk  # noqa: E402

TABLES = ("region", "nation", "supplier", "customer", "partsupp", "orders", "lineitem")
JOIN_SQL = ("SELECT count(*) FROM lineitem l JOIN orders o "
            "ON l.l_orderkey = o.o_orderkey")
DEFAULT_CONFIG = ROOT / "configs" / "server.yaml"
DEFAULT_OUTPUT = ROOT / "results" / "exp2_cost_model" / "microbench.json"
REPS = 3


def rows_of(env, db: str, prelude: list[str], table: str) -> int:
    res = run_psql(env, db, prelude + [f"SELECT count(*) FROM {table}"])
    if res.rc != 0:
        raise RuntimeError(f"{table} 行数查询失败：{res.err.strip() or f'psql rc={res.rc}'}")
    try:
        return int(res.out.strip())
    except ValueError as exc:
        raise ValueError(f"{table} 的行数查询未返回整数") from exc


def is_target(node: dict, table: str | None) -> bool:
    if table is not None:
        return node.get("Relation Name") == table and "Scan" in node.get("Node Type", "")
    return is_join(node) or provider(node) == "GpuJoin"


def measure(env, db: str, prelude: list[str], sql: str, mode: str, *,
            table: str | None = None, reps: int = REPS) -> dict:
    times = []
    gpu_nodes = []
    target_matches = []
    try:
        for _ in range(reps):
            doc, _ = explain_json(env, db, sql, prelude)
            elapsed = doc["Execution Time"]
            if (isinstance(elapsed, bool) or not isinstance(elapsed, (int, float))
                    or not math.isfinite(elapsed) or elapsed <= 0):
                raise ValueError("EXPLAIN 返回的执行耗时无效")

            plan = doc["Plan"]
            nodes = [node for _, node in walk(plan)]
            gpu_nodes.append(sum(device(node) == "gpu" for node in nodes))
            target_matches.append(any(
                device(node) == mode and node.get("Actual Loops", 0) > 0 and is_target(node, table)
                for node in nodes
            ))
            if mode == "gpu" and plan_fallback_rows(plan):
                raise ValueError("执行计划记录了 GPU 回退到 CPU")
            times.append(elapsed)
    except (OSError, RuntimeError, KeyError, TypeError, ValueError) as exc:
        return {"error": str(exc), "gpu_nodes": gpu_nodes}

    if mode == "gpu" and table is not None and not any(gpu_nodes):
        return {"error": f"{table} 的计划未选择 GPU 扫描", "gpu_nodes": gpu_nodes, "skipped": True}
    if not all(target_matches) or (mode == "cpu" and any(gpu_nodes)):
        operator = "扫描" if table is not None else "连接"
        return {"error": f"执行计划与 {mode.upper()} {operator}不符", "gpu_nodes": gpu_nodes}
    return {"ms": round(statistics.median(times), 3), "gpu_nodes": gpu_nodes}


def fit(rows: list[int], times: list[float]) -> dict:
    slope, intercept = statistics.linear_regression(rows, times)
    if not math.isfinite(slope) or not math.isfinite(intercept) or slope <= 0:
        raise ValueError("线性拟合未得到正的每行耗时")
    return {"startup_ms": round(intercept, 4),
            "ms_per_mrow": round(slope * 1e6, 4),
            "rows_per_ms": round(1.0 / slope, 1)}


def run_benchmark(env, db: str, gpu_mode: str, reps: int) -> tuple[dict, bool]:
    options = {"max_parallel_workers_per_gather": "0"}
    cpu_prelude = guc_prelude(
        {**options, "pg_strom.enabled": "off"}, env.statement_timeout_s,
    )
    gpu_options = {**options, "pg_strom.enabled": "on"}
    if gpu_mode == "force":
        gpu_options["pg_strom.force_device"] = "'gpu'"
    else:
        gpu_options.update({
            "pg_strom.gpu_setup_cost": "0",
            "pg_strom.gpu_tuple_cost": "0",
            "pg_strom.gpu_operator_cost": "0",
        })
    gpu_prelude = guc_prelude(gpu_options, env.statement_timeout_s)

    out = {"tables": {}, "fit": {}, "join": {}}
    failed = False
    for table in TABLES:
        rows = rows_of(env, db, cpu_prelude, table)
        sql = f"SELECT count(*) FROM {table}"
        cpu = measure(env, db, cpu_prelude, sql, "cpu", table=table, reps=reps)
        gpu = measure(env, db, gpu_prelude, sql, "gpu", table=table, reps=reps)
        out["tables"][table] = {"rows": rows, "cpu": cpu, "gpu": gpu}
        failed |= "error" in cpu or ("error" in gpu and not gpu.get("skipped"))
        print(table, rows, cpu, gpu, flush=True)

    for mode in ("cpu", "gpu"):
        points = [(entry["rows"], entry[mode]["ms"]) for entry in out["tables"].values()
                  if "ms" in entry[mode]]
        if len({rows for rows, _ in points}) < 2:
            out["fit"][mode] = {"error": "需要至少两个行数不同的有效扫描测量点"}
            failed = True
            continue
        rows, times = zip(*points)
        try:
            out["fit"][mode] = fit(list(rows), list(times))
        except ValueError as exc:
            out["fit"][mode] = {"error": str(exc)}
            failed = True

    cpu_join = measure(env, db, cpu_prelude, JOIN_SQL, "cpu", reps=reps)
    gpu_join = measure(env, db, gpu_prelude, JOIN_SQL, "gpu", reps=reps)
    out["join"] = {"sql": JOIN_SQL, "cpu": cpu_join, "gpu": gpu_join}
    return out, failed or "error" in cpu_join or "error" in gpu_join


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="数据库配置文件")
    parser.add_argument("--out", type=Path, help="写入新 JSON 文件，路径必须尚不存在")
    parser.add_argument("--gpu-mode", choices=("force", "planner"), default="force",
                        help="force 使用旧服务器的 force_device；planner 通过代价参数选择 GPU")
    args = parser.parse_args(argv)
    if args.config and not args.out:
        parser.error("指定 --config 时须同时指定 --out")

    output = args.out or DEFAULT_OUTPUT
    try:
        if args.out and (output.exists() or output.is_symlink()):
            raise FileExistsError(f"输出路径已存在：{output}")
        env = load_env(args.config or DEFAULT_CONFIG)
        db = env.databases.get("tpch")
        if not isinstance(db, str) or not db.strip():
            raise ValueError("配置缺少 postgres.databases.tpch")
        reps = env.reps if args.config else REPS
        if reps < 1 or env.statement_timeout_s < 1:
            raise ValueError("测量次数和查询超时必须为正数")
        result, failed = run_benchmark(env, db, args.gpu_mode, reps)

        write_output = not failed or args.out is not None
        if write_output:
            payload = json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False) + "\n"
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x" if args.out else "w", encoding="utf-8") as stream:
                stream.write(payload)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"微基准失败：{exc}", file=sys.stderr)
        return 1

    print(json.dumps(result["fit"], ensure_ascii=False))
    print("join", result["join"])
    if write_output:
        print("written", output)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
