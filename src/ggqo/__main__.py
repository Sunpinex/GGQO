"""使用配置执行单条查询并记录实际计划与结果。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from yaml import YAMLError

from .config import load_env, load_env_fixed
from .runner import MODES, record_succeeded, run_case
from .splits import assert_allowed, load_splits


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
    parser.add_argument("--guc", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--out", type=Path, help="写入新的 JSONL 文件")
    parser.add_argument("--append", action="store_true", help="允许追加到已有输出文件")
    parser.add_argument("--allow-test", action="store_true")
    args = parser.parse_args(argv)

    if args.append and args.out is None:
        parser.error("--append 需要指定 --out")

    gucs = {}
    for item in args.guc:
        key, separator, value = item.partition("=")
        if not separator or not key.strip() or not value.strip():
            parser.error(f"--guc 需要 KEY=VALUE 形式：{item}")
        gucs[key.strip()] = value.strip()

    try:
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

    records = run_case(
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
        allow_test=args.allow_test,
    )
    print(json.dumps(records[-1], ensure_ascii=False, indent=2))
    return int(not all(record_succeeded(record) for record in records))


if __name__ == "__main__":
    raise SystemExit(main())
