"""统一执行入口：同一 SQL 与配置产生同一种运行记录。"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from threading import Barrier

from .config import Env, guc_prelude
from .db import explain_json, result_digest
from .gpu_memory import GpuMemorySampler
from .intervals import activity_segments
from .labels import plan_fallback_rows
from .plan import logical_plan, node_records, partition_scan_aliases, placement_mismatches, summarize
from .record import append_jsonl, make_record, new_run_id

_PARALLEL_COST_GUCS = {
    "parallel_setup_cost": "0",
    "parallel_tuple_cost": "0",
}

MODES = {
    "native": {},
    "cpu": {"pg_strom.enabled": "off"},
    "gpu_on": {"pg_strom.enabled": "on"},
    "par_on": {
        "max_parallel_workers_per_gather": "2",
        **_PARALLEL_COST_GUCS,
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


def execution_gucs(mode: str, gucs: dict | None, target_plan: dict | None) -> dict:
    mode_gucs = dict(MODES[mode])
    if target_plan is not None and "workers" in target_plan:
        workers = target_plan["workers"]
        mode_gucs["max_parallel_workers_per_gather"] = str(workers)
        if workers > 0:
            mode_gucs.update(_PARALLEL_COST_GUCS)
            if "pg_strom.device_map" in (gucs or {}):
                mode_gucs["pg_strom.device_map_workers"] = str(workers)
    mode_gucs.update(gucs or {})
    return mode_gucs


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
    target_plan: dict | None = None,
    fallback_native: bool = False,
    allow_test: bool = False,
    gpu_memory_interval_ms: int | None = None,
    _explain_barrier: Barrier | None = None,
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
    if gpu_memory_interval_ms is not None and (
        type(gpu_memory_interval_ms) is not int or gpu_memory_interval_ms < 1
    ):
        raise ValueError("显存采样间隔必须为正整数毫秒")

    mode_gucs = execution_gucs(mode, gucs, target_plan)
    prelude = guc_prelude(mode_gucs, env.statement_timeout_s)

    cache_state = "unwarmed"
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
        root = None
        observed = None
        result = None
        status = "ok"
        error = None
        planning_ms = None
        execution_ms = None
        wall_ms = None
        explain_wall_ms = None
        explain_start_epoch_ns = None
        explain_end_epoch_ns = None
        digest_wall_ms = None
        fallback_rows = 0
        sampler = GpuMemorySampler(gpu_memory_interval_ms) if gpu_memory_interval_ms is not None else None

        try:
            if _explain_barrier is not None:
                _explain_barrier.wait()
            try:
                with sampler if sampler is not None else nullcontext():
                    explain_start_epoch_ns = time.time_ns()
                    try:
                        doc, explain_res = explain_json(env, db, sql, prelude)
                    finally:
                        explain_end_epoch_ns = time.time_ns()
            finally:
                if _explain_barrier is not None:
                    _explain_barrier.wait()
            explain_wall_ms = explain_res.elapsed_ms
            root = doc["Plan"]
            observed = logical_plan(root, partition_scan_aliases(explain_res.err))
            summary = summarize(root, observed)
            nodes = node_records(root)
            fallback_rows = plan_fallback_rows(root)
            planning_ms = doc.get("Planning Time")
            execution_ms = doc.get("Execution Time")
            n_rows, digest, digest_res = result_digest(env, db, sql, prelude)
            digest_wall_ms = digest_res.elapsed_ms
            result = {"n": n_rows, "hash": digest, "method": "count+hashtext"}
            wall_ms = round(explain_res.elapsed_ms + digest_res.elapsed_ms, 3)
        except Exception as exc:  # noqa: BLE001 - 记录失败原因
            status = "timeout" if "timeout" in str(exc).lower() else "error"
            error = str(exc) or type(exc).__name__
            wall_ms = round((time.monotonic() - t0) * 1000, 3)

        _, mismatches = check_constraints(mode, summary)
        if target_plan is not None:
            if observed is None:
                mismatches.append("未取得可比较的实际执行计划")
            else:
                mismatches.extend(placement_mismatches(target_plan, observed, summary))
        fallback = {
            "policy": str(mode_gucs.get(
                "pg_strom.cpu_fallback", env_fixed.get("cpu_fallback", "unknown")
            )).strip("'\""),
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
            target_plan=target_plan,
            actual_plan=root,
            logical_plan=observed,
            result=result,
            timing={
                "planning_ms": planning_ms,
                "execution_ms": execution_ms,
                "wall_ms": wall_ms,
                "explain_wall_ms": explain_wall_ms,
                "explain_start_epoch_ns": explain_start_epoch_ns,
                "explain_end_epoch_ns": explain_end_epoch_ns,
                "digest_wall_ms": digest_wall_ms,
            },
            status=status,
            error=error,
            fallback=fallback,
            match=not mismatches,
            mismatches=mismatches,
            cache_state=cache_state,
            rep=rep,
            run_id=run_id,
            split=split,
            split_sha256=splits.get("sha256"),
        )
        if warmup_error is not None:
            record["cache"]["warmup_error"] = warmup_error
        if sampler is not None and explain_start_epoch_ns is not None:
            record["resources"] = {"gpu_memory": sampler.report()}
        if fallback_native and target_plan is not None and not record_succeeded(record):
            timeout = mode_gucs.get("statement_timeout")
            (native,) = run_case(
                env=env, env_fixed=env_fixed, splits=splits, bench=bench,
                query_id=query_id, sql=sql, mode="native", reps=1,
                gucs={"statement_timeout": timeout} if timeout else None, allow_test=allow_test,
                gpu_memory_interval_ms=gpu_memory_interval_ms,
            )
            record["recovery"] = native
        if out_path:
            append_jsonl(out_path, record)
        records.append(record)

    return records


def _group_windows(records: list[dict]) -> dict:
    windows = []
    for record in records:
        timing = record["timing"]
        start, end = timing["explain_start_epoch_ns"], timing["explain_end_epoch_ns"]
        if start is not None and end is not None and start < end:
            windows.append((start, end))
    summary = {"window": "explain_analyze_client", "observed_members": len(windows)}
    if windows:
        interval_ns = max(end for _, end in windows) - min(start for start, _ in windows)
        overlap_ns = peak = 0
        for duration, (active,) in activity_segments(windows):
            peak = max(peak, active)
            if active > 1:
                overlap_ns += duration
        summary.update({
            "group_span_ms": interval_ns / 1_000_000,
            "overlap_ms": overlap_ns / 1_000_000,
            "peak_active_windows": peak,
        })
    return summary


def run_concurrent_cases(
    *, copies: int, env: Env, reps: int | None = None, out_path: str | Path | None = None, **options,
) -> list[dict]:
    """用不同数据库会话执行同一查询，以组为单位对齐实测窗口。"""
    if type(copies) is not int or copies < 2:
        raise ValueError("并发执行需要至少两个会话")
    n_reps = env.reps if reps is None else reps
    if type(n_reps) is not int or n_reps < 1:
        raise ValueError("重复次数必须为正整数")
    member_env = replace(env, warmup=False)

    def run_member(barrier: Barrier) -> dict:
        try:
            (record,) = run_case(env=member_env, reps=1, _explain_barrier=barrier, **options)
            return record
        except BaseException:
            barrier.abort()
            raise

    records = []
    with ThreadPoolExecutor(max_workers=copies) as pool:
        for rep in range(1, n_reps + 1):
            barrier = Barrier(copies, timeout=env.statement_timeout_s + 45)
            try:
                members = [pool.submit(run_member, barrier) for _ in range(copies)]
                group = [member.result() for member in members]
            except BaseException:
                barrier.abort()
                raise
            group_id = new_run_id()
            windows = _group_windows(group)
            for member, record in enumerate(group, start=1):
                record["rep"] = rep
                record.setdefault("resources", {})["query_concurrency"] = {
                    "group_id": group_id, "members": copies, "member": member, **windows,
                }
                if out_path:
                    append_jsonl(out_path, record)
                records.append(record)
    return records
