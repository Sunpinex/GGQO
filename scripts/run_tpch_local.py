"""在本机串行交错运行 TPC-H SF1 的三组实验。"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
from random import Random
from statistics import median
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import guc_prelude, load_env, load_env_fixed  # noqa: E402
from ggqo.db import explain_json, run_psql  # noqa: E402
from ggqo.plan import device, walk  # noqa: E402
from ggqo.record import append_jsonl, new_run_id  # noqa: E402
from ggqo.runner import MODES, record_succeeded, run_case  # noqa: E402
from ggqo.splits import assert_allowed, load_splits  # noqa: E402

QUERY_IDS = range(1, 23)


def load_protocol(path: Path) -> dict:
    protocol = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(protocol, dict) or type(protocol.get("seed")) is not int:
        raise ValueError("本机实验协议须包含整数 seed")
    timeout = protocol.get("statement_timeout_s")
    if type(timeout) is not int or timeout < 1:
        raise ValueError("statement_timeout_s 须为正整数")
    arms = protocol.get("arms")
    if not isinstance(arms, dict) or set(arms) != {"cpu", "native", "gpu_on"}:
        raise ValueError("本机实验须配置 cpu、native 和 gpu_on 三组设置")
    overrides = [protocol.get(key, {}) for key in ("gpu_overrides", "all_arm_overrides")]
    if any(not isinstance(section, dict) or any(
        type(query) is not int or query not in QUERY_IDS for query in section
    ) for section in overrides):
        raise ValueError("查询覆盖设置的键须为 TPC-H 查询编号")
    gucs = [*arms.values(), *(settings for section in overrides for settings in section.values())]
    if any(not isinstance(settings, dict) or any(
        not isinstance(key, str) or not isinstance(value, str)
        for key, value in settings.items()
    ) for settings in gucs):
        raise ValueError("会话设置名称和值须为字符串")
    last = protocol.get("last_queries", [])
    if not isinstance(last, list) or any(
        type(query) is not int or query not in QUERY_IDS for query in last
    ) or len(last) != len(set(last)):
        raise ValueError("last_queries 须为无重复的 TPC-H 查询编号列表")
    return protocol


def wait_for_gpu(env, db: str, settings: dict) -> None:
    statements = guc_prelude(settings, 3) + [
        "EXPLAIN (FORMAT JSON) SELECT count(*) FROM lineitem",
    ]
    deadline = time.monotonic() + 20
    while True:
        result = run_psql(env, db, statements, timeout_s=4)
        if result.rc == 0 and any(
            device(node) == "gpu" for _, node in walk(json.loads(result.out)[0]["Plan"])
        ):
            return
        if time.monotonic() >= deadline:
            detail = result.err.strip() or "就绪探测的计划没有 GPU 节点"
            raise RuntimeError(f"PostgreSQL 或 PG-Strom 未就绪。{detail}")
        time.sleep(1)


def summarize(records: dict, warmups: dict, reps: int) -> dict:
    arms = {}
    digests = []
    for mode, entries in records.items():
        times = []
        failures = []
        gpu_count = 0
        for record in entries:
            result = record["result"]
            elapsed = record["timing"]["execution_ms"]
            if result is not None:
                digests.append((result["n"], result["hash"]))
            if (record_succeeded(record) and result is not None
                    and type(elapsed) in (float, int) and math.isfinite(elapsed) and elapsed > 0):
                times.append(elapsed)
                gpu_count += record["actual"]["summary"].get("gpu_executed_nodes", 0) > 0
            else:
                failures.append({key: record[key] for key in (
                    "rep", "status", "error", "constraints", "fallback", "result", "timing"
                )})
        arms[mode] = {
            "recorded": len(entries),
            "valid": len(times),
            "gpu_records": gpu_count,
            "median_execution_ms": median(times) if times else None,
            "failures": failures,
        }
    complete = all(arm["recorded"] == reps for arm in arms.values())
    valid = all(arm["valid"] == reps for arm in arms.values())
    equal = len(set(digests)) == 1 if complete and len(digests) == reps * len(arms) else None
    warm = all(entry["status"] in {"ok", "skipped"} for entry in warmups.values())
    return {"complete": complete, "results_equal": equal, "accepted": valid and equal is True and warm,
            "warmup": warmups, "arms": arms}


def execute_batch(args, env, protocol, metadata, splits, queries) -> int:
    db = env.databases["tpch"]
    measured = replace(env, warmup=False)
    arms = {mode: {**MODES[mode], **gucs} for mode, gucs in protocol["arms"].items()}
    rng = Random(protocol["seed"])
    cases = []
    batch_id = new_run_id()
    indexes = []
    error = None
    interrupted = False
    args.out.mkdir(parents=True, exist_ok=False)
    records_path = args.out / "records.jsonl"
    with records_path.open("x", encoding="utf-8"):
        pass
    try:
        snapshot = run_psql(
            measured, db,
            ["SELECT indexdef FROM pg_indexes WHERE schemaname='public' ORDER BY indexname"],
            timeout_s=5,
        )
        if snapshot.rc:
            raise RuntimeError(snapshot.err.strip() or "读取索引定义失败")
        indexes = snapshot.out.splitlines()
        for query, sql in queries.items():
            settings = {
                mode: {
                    **base,
                    **protocol.get("all_arm_overrides", {}).get(query, {}),
                    **(protocol.get("gpu_overrides", {}).get(query, {}) if mode != "cpu" else {}),
                }
                for mode, base in arms.items()
            }
            records = {mode: [] for mode in arms}
            warmups = {
                mode: {"status": "pending" if env.warmup else "skipped"} for mode in arms
            }
            try:
                wait_for_gpu(measured, db, arms["gpu_on"])
                if env.warmup:
                    order = list(arms)
                    rng.shuffle(order)
                    for mode in order:
                        prelude = guc_prelude(settings[mode], env.statement_timeout_s)
                        try:
                            explain_json(measured, db, sql, prelude)
                        except (OSError, RuntimeError, ValueError) as exc:
                            warmups[mode] = {"status": "error", "error": str(exc)}
                            wait_for_gpu(measured, db, arms["gpu_on"])
                        else:
                            warmups[mode] = {"status": "ok"}
                for rep in range(1, env.reps + 1):
                    order = list(arms)
                    rng.shuffle(order)
                    for position, mode in enumerate(order, start=1):
                        (record,) = run_case(
                            env=measured, env_fixed=metadata, splits=splits, bench="tpch",
                            query_id=str(query), sql=sql, mode=mode, reps=1, gucs=settings[mode],
                        )
                        record["rep"] = rep
                        record["pair"] = {
                            "id": f"{batch_id}:{query}:{rep}",
                            "position": position,
                        }
                        warmup = warmups[mode]
                        record["cache"]["warmup"] = warmup
                        record["cache"]["state"] = {
                            "ok": "warm", "skipped": "unwarmed",
                            "error": "unknown", "pending": "unknown",
                        }[warmup["status"]]
                        append_jsonl(records_path, record)
                        records[mode].append(record)
                        if record["status"] != "ok":
                            wait_for_gpu(measured, db, arms["gpu_on"])
            finally:
                case = summarize(records, warmups, env.reps)
                cases.append({"query_id": query, **case})
                print(f"Q{query} {'通过' if case['accepted'] else '未通过'}", flush=True)
    except KeyboardInterrupt:
        error = "运行被中断"
        interrupted = True
    except (OSError, RuntimeError, ValueError) as exc:
        error = str(exc)

    accepted = sum(case["accepted"] for case in cases)
    summary = {
        "batch_id": batch_id,
        "suite": "TPC-H", "scale_factor": 1, "environment": metadata,
        "config": str(args.config.resolve()), "protocol": str(args.protocol.resolve()),
        "settings": protocol, "repetitions": env.reps, "indexes": indexes,
        "requested_queries": list(queries),
        "expected_records": len(queries) * env.reps * len(arms),
        "recorded": sum(arm["recorded"] for case in cases for arm in case["arms"].values()),
        "accepted_queries": accepted, "error": error, "queries": cases,
    }
    summary_path = args.out / "summary.json"
    with summary_path.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    if error is not None:
        print(error, file=sys.stderr)
    print(f"通过 {accepted}/{len(queries)}，汇总见 {summary_path}")
    return 130 if interrupted else int(error is not None or accepted != len(queries))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/local.yaml")
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/tpch_sf1.yaml")
    parser.add_argument("--out", required=True, type=Path, help="新建的输出目录")
    parser.add_argument("--query", action="append", type=int, choices=QUERY_IDS,
                        help="查询编号，可重复指定。省略时运行全部 22 条")
    parser.add_argument("--reps", type=int, help="每条查询每组的正式重复次数")
    args = parser.parse_args(argv)
    try:
        protocol = load_protocol(args.protocol)
        env = load_env(args.config)
        reps = env.reps if args.reps is None else args.reps
        if reps < 1:
            raise ValueError("重复次数须为正整数")
        if not env.env_fixed_path or not env.databases.get("tpch"):
            raise ValueError("数据库配置须指定本机环境记录和 TPC-H 数据库")
        env = replace(env, reps=reps, statement_timeout_s=protocol["statement_timeout_s"])
        metadata = load_env_fixed(env.env_fixed_path)
        splits = load_splits(args.config.resolve().parent / "splits.json")
        selected = set(args.query or QUERY_IDS)
        last = protocol.get("last_queries", [])
        order = sorted(selected.difference(last)) + [query for query in last if query in selected]
        queries = {}
        for query in order:
            assert_allowed(splits, "tpch", str(query))
            path = ROOT / "data/tpch_queries" / f"tpch-{query:02}.sql"
            queries[query] = path.read_text(encoding="utf-8")
    except (OSError, ValueError, KeyError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    try:
        return execute_batch(args, env, protocol, metadata, splits, queries)
    except OSError as exc:
        print(f"无法写入批量输出。{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
