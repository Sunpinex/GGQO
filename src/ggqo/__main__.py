"""命令行入口：python -m ggqo --bench tpch --query-id demo --mode cpu ..."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_env, load_env_fixed
from .runner import MODES, run_case
from .splits import load_splits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ggqo")
    parser.add_argument("--config", default="configs/server.yaml")
    parser.add_argument("--env-fixed", help="覆盖配置选用的环境记录")
    parser.add_argument("--splits", default="configs/splits.json")
    parser.add_argument("--bench", required=True, choices=["tpch", "tpcds", "job"])
    parser.add_argument("--query-id", required=True)
    parser.add_argument("--sql", default=None)
    parser.add_argument("--sql-file", default=None)
    parser.add_argument("--mode", default="native", choices=sorted(MODES))
    parser.add_argument("--reps", type=int, default=None)
    parser.add_argument("--guc", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--out", default=None)
    parser.add_argument("--allow-test", action="store_true")
    args = parser.parse_args(argv)

    if args.sql:
        sql = args.sql
    elif args.sql_file:
        sql = Path(args.sql_file).read_text(encoding="utf-8")
    else:
        parser.error("需要 --sql 或 --sql-file")

    gucs = {}
    for item in args.guc:
        key, _, value = item.partition("=")
        if not _:
            parser.error(f"--guc 需要 KEY=VALUE 形式：{item}")
        gucs[key] = value

    env = load_env(args.config)
    env_fixed = load_env_fixed(args.env_fixed or env.env_fixed_path or "configs/env_fixed.json")
    splits = load_splits(args.splits)

    records = run_case(
        env=env,
        env_fixed=env_fixed,
        splits=splits,
        bench=args.bench,
        query_id=args.query_id,
        sql=sql,
        mode=args.mode,
        out_path=args.out,
        reps=args.reps,
        gucs=gucs,
        allow_test=args.allow_test,
    )
    print(json.dumps(records[-1], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
