"""统一执行入口：同一 SQL 与配置产生同一种运行记录。"""
from __future__ import annotations

import time
from pathlib import Path

from .config import Env, guc_prelude
from .db import explain_json, result_digest
from .labels import plan_fallback_rows
from .plan import node_records, summarize
from .record import append_jsonl, make_record, new_run_id

MODES = {
    "native": {},
    "cpu": {"pg_strom.enabled": "off"},
    "gpu_on": {"pg_strom.enabled": "on"},
    "par_on": {
        "max_parallel_workers_per_gather": "2",
        "parallel_setup_cost": "0",
        "parallel_tuple_cost": "0",
    },
    "par_off": {"max_parallel_workers_per_gather": "0"},
}


def check_constraints(mode: str, summary: dict) -> tuple[bool, list]:
    mismatches = []
    if mode == "cpu" and summary.get("gpu_nodes", 0) != 0:
        mismatches.append(f"请求纯 CPU，实际 GPU 节点数 {summary.get('gpu_nodes')}")
    if mode == "gpu_on" and summary.get("gpu_executed_nodes", 0) < 1:
        mismatches.append("请求 GPU 路径，实际没有执行 GPU 节点")
    if mode == "par_off" and summary.get("workers_launched", 0) != 0:
        mismatches.append(f"请求串行，实际启动 {summary.get('workers_launched')} 个 workers")
    if mode == "par_on" and summary.get("workers_launched", 0) < 1:
        mismatches.append("请求并行，实际没有启动 workers")
    return (len(mismatches) == 0, mismatches)


def record_succeeded(record: dict) -> bool:
    return (
        record["status"] == "ok"
        and record["constraints"]["match"]
        and not record["fallback"]["signal"]
    )


def run_case(
    *,
    env: Env,
    env_fixed: dict,
    splits: dict,
    bench: str,
    query_id: str,
    sql: str,
    mode: str,
    out_path: str | Path | None = None,
    reps: int | None = None,
    gucs: dict | None = None,
    allow_test: bool = False,
) -> list[dict]:
    from .splits import assert_allowed

    split = assert_allowed(splits, bench, query_id, allow_test=allow_test)
    if mode not in MODES:
        raise ValueError(f"未知模式 {mode}，可选：{sorted(MODES)}")
    db = env.databases.get(bench)
    if not db:
        raise ValueError(f"配置里没有 {bench} 对应的数据库")
    n_reps = env.reps if reps is None else reps
    if type(n_reps) is not int or n_reps < 1:
        raise ValueError("重复次数必须为正整数")

    mode_gucs = dict(MODES[mode])
    mode_gucs.update(gucs or {})
    prelude = guc_prelude(mode_gucs, env.statement_timeout_s)

    cache_state = "cold"
    warmup_error = None
    if env.warmup:
        try:
            explain_json(env, db, sql, prelude)
        except (OSError, RuntimeError, ValueError) as error:
            cache_state = "unknown"
            warmup_error = str(error)
        else:
            cache_state = "warm"

    run_id = new_run_id()
    records = []

    for rep in range(1, n_reps + 1):
        t0 = time.monotonic()
        summary: dict = {}
        nodes: list = []
        result = None
        status = "ok"
        error = None
        planning_ms = None
        execution_ms = None
        wall_ms = None
        fallback_rows = 0

        try:
            doc, explain_res = explain_json(env, db, sql, prelude)
            root = doc["Plan"]
            summary = summarize(root)
            nodes = node_records(root)
            fallback_rows = plan_fallback_rows(root)
            planning_ms = doc.get("Planning Time")
            execution_ms = doc.get("Execution Time")
            n_rows, digest, digest_res = result_digest(env, db, sql, prelude)
            result = {"n": n_rows, "hash": digest, "method": "count+hashtext"}
            wall_ms = round(explain_res.elapsed_ms + digest_res.elapsed_ms, 3)
        except Exception as exc:  # noqa: BLE001 - 记录失败原因
            status = "timeout" if "timeout" in str(exc).lower() else "error"
            error = str(exc)
            wall_ms = round((time.monotonic() - t0) * 1000, 3)

        match, mismatches = check_constraints(mode, summary)
        fallback = {
            "policy": env_fixed.get("cpu_fallback", "unknown"),
            "signal": bool(fallback_rows) or "fallback" in (error or "").lower(),
            "rows": fallback_rows,
        }
        record = make_record(
            env_fixed=env_fixed,
            bench=bench,
            query_id=query_id,
            db=db,
            sql=sql,
            mode=mode,
            gucs=mode_gucs,
            summary=summary,
            nodes=nodes,
            result=result,
            timing={
                "planning_ms": planning_ms,
                "execution_ms": execution_ms,
                "wall_ms": wall_ms,
            },
            status=status,
            error=error,
            fallback=fallback,
            match=match,
            mismatches=mismatches,
            cache_state=cache_state,
            rep=rep,
            run_id=run_id,
            split=split,
        )
        if warmup_error is not None:
            record["cache"]["warmup_error"] = warmup_error
        if out_path:
            append_jsonl(out_path, record)
        records.append(record)

    return records
