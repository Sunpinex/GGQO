"""使用配置执行单条查询并记录实际计划与结果。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from yaml import YAMLError

from .config import exact_join_order_requested, load_env, load_env_fixed, setting_enabled
from .plan import placement_target, target_device_map
from .runner import MODES, record_succeeded, run_case, run_concurrent_cases
from .splits import assert_allowed, canonical_query_id, load_splits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ggqo")
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    parser.add_argument("--env-fixed", type=Path, help="覆盖配置选用的环境记录")
    parser.add_argument("--splits", type=Path, help="覆盖默认的划分文件")
    parser.add_argument("--bench", required=True, choices=["tpch", "tpcds", "job"])
    parser.add_argument("--query-id", required=True)
    query = parser.add_mutually_exclusive_group(required=True)
    query.add_argument("--sql")
    query.add_argument("--sql-file", type=Path)
    parser.add_argument("--mode", default="native", choices=sorted(MODES))
    parser.add_argument("--reps", type=int, default=None)
    parser.add_argument("--concurrent-copies", type=int, default=1,
                        help="用指定数量的会话同时执行同一查询")
    parser.add_argument("--gpu-memory-interval-ms", type=int,
                        help="采样本机整卡显存，单位毫秒")
    parser.add_argument("--guc", action="append", default=[], metavar="KEY=VALUE")
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--device-map", metavar="ASSIGNMENTS",
                           help="指定算子设备，例如 scan:l=gpu;join:l+o=cpu")
    placement.add_argument("--target-plan", type=Path, help="结构化目标计划 JSON，- 表示标准输入")
    parser.add_argument("--fallback-native", action="store_true", help="指定计划失败时另记一次原生执行")
    parser.add_argument("--out", type=Path, help="写入新的 JSONL 文件")
    parser.add_argument("--append", action="store_true", help="允许追加到已有输出文件")
    parser.add_argument("--allow-test", action="store_true")
    args = parser.parse_args(argv)

    if args.gpu_memory_interval_ms is not None and args.gpu_memory_interval_ms < 1:
        parser.error("显存采样间隔必须为正整数毫秒")

    if args.concurrent_copies < 1:
        parser.error("并发会话数必须为正整数")

    if args.append and args.out is None:
        parser.error("--append 需要指定 --out")

    gucs = {}
    for item in args.guc:
        key, separator, value = item.partition("=")
        if not separator or not key.strip() or not value.strip():
            parser.error(f"--guc 需要 KEY=VALUE 形式：{item}")
        gucs[key.strip()] = value.strip()

    try:
        target_plan = None
        device_map = args.device_map
        if args.target_plan is not None:
            plan_text = (sys.stdin.read() if str(args.target_plan) == "-"
                         else args.target_plan.read_text(encoding="utf-8"))
            device_map, target_plan = target_device_map(
                json.loads(plan_text), exact_join_order=exact_join_order_requested(gucs),
                hard_prune=setting_enabled(gucs, "pg_strom.device_map_hard_prune"),
            )
        elif device_map is not None:
            target_plan = placement_target(device_map)
        if args.fallback_native and target_plan is None:
            parser.error("--fallback-native 需要指定 --target-plan 或 --device-map")
        if device_map is not None:
            if "pg_strom.device_map" in gucs:
                parser.error("目标计划与 --guc pg_strom.device_map 只能选一种")
            escaped_map = device_map.replace("\\", "\\\\").replace("'", "''")
            gucs["pg_strom.device_map"] = f"E'{escaped_map}'"
        if (target_plan is not None and "workers" in target_plan
                and "max_parallel_workers_per_gather" in gucs):
            parser.error("目标计划的 workers 与该会话设置只能选一种")
        sql = args.sql if args.sql is not None else args.sql_file.read_text(encoding="utf-8")
        if not sql.strip():
            parser.error("SQL 不能为空")
        env = load_env(args.config)
        metadata = args.env_fixed or env.env_fixed_path
        if metadata is None:
            parser.error("请在配置中指定 environment.metadata，或使用 --env-fixed")
        env_fixed = load_env_fixed(metadata)
        sibling_splits = Path(env.config_path).with_name("splits.json")
        default_splits = sibling_splits if sibling_splits.is_file() else Path("configs/splits.json")
        splits = load_splits(args.splits or default_splits)
        if args.sql_file:
            file_id = canonical_query_id(splits, args.bench, args.sql_file.name)
            known_ids = splits["splits"].get(args.bench, {})
            if file_id in known_ids and file_id != canonical_query_id(splits, args.bench, args.query_id):
                parser.error(f"SQL 文件的查询编号是 {file_id}，与 --query-id 不一致")
        assert_allowed(splits, args.bench, args.query_id, allow_test=args.allow_test)
        if not env.databases.get(args.bench):
            parser.error(f"配置中缺少 {args.bench} 对应的数据库")
        reps = env.reps if args.reps is None else args.reps
        if reps < 1:
            parser.error("重复次数必须为正整数")
        if args.out and not args.append:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", encoding="utf-8"):
                pass
    except (OSError, ValueError, YAMLError) as error:
        parser.error(str(error))

    run = run_case if args.concurrent_copies == 1 else run_concurrent_cases
    concurrency = {"copies": args.concurrent_copies} if args.concurrent_copies > 1 else {}
    records = run(
        env=env,
        env_fixed=env_fixed,
        splits=splits,
        bench=args.bench,
        query_id=args.query_id,
        sql=sql,
        mode=args.mode,
        out_path=args.out,
        reps=reps,
        gucs=gucs,
        target_plan=target_plan,
        fallback_native=args.fallback_native,
        allow_test=args.allow_test,
        gpu_memory_interval_ms=args.gpu_memory_interval_ms,
        **concurrency,
    )
    print(json.dumps(records[-1], ensure_ascii=False, indent=2))
    return int(not all(record_succeeded(record) for record in records))


if __name__ == "__main__":
    raise SystemExit(main())
