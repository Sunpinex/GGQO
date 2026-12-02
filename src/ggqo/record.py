"""统一运行记录格式与 JSONL 写入。"""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "ggqo.record.v2"


def sql_sha256(sql: str) -> str:
    return hashlib.sha256(sql.encode("utf-8")).hexdigest()


def new_run_id() -> str:
    return uuid.uuid4().hex


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_record(
    *,
    env_fixed: dict,
    bench: str,
    query_id: str,
    split: str,
    db: str,
    sql: str,
    mode: str,
    gucs: dict,
    summary: dict,
    nodes: list,
    result: dict | None,
    timing: dict,
    status: str,
    error: str | None,
    fallback: dict,
    match: bool,
    mismatches: list,
    cache_state: str,
    rep: int,
    run_id: str,
    target_plan: dict | None = None,
    actual_plan: dict | None = None,
    logical_plan: dict | None = None,
    split_sha256: str | None = None,
) -> dict:
    return {
        "schema": SCHEMA,
        "run_id": run_id,
        "ts_utc": utc_now(),
        "env": env_fixed,
        "query": {
            "bench": bench,
            "id": query_id,
            "split": split,
            "split_sha256": split_sha256,
            "db": db,
            "sql": sql,
            "sql_sha256": sql_sha256(sql),
        },
        "requested": {
            "mode": mode,
            "gucs": gucs,
            "target_plan": target_plan,
        },
        "actual": {
            "plan_sha256": summary.get("plan_sha256"),
            "summary": summary,
            "nodes": nodes,
            "plan": actual_plan,
            "logical_plan": logical_plan,
        },
        "constraints": {"match": match, "mismatches": mismatches},
        "result": result,
        "timing": timing,
        "status": status,
        "error": error,
        "fallback": fallback,
        "cache": {"state": cache_state},
        "rep": rep,
    }


def append_jsonl(path: str | Path, record: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
