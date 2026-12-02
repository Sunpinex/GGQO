# -*- coding: utf-8 -*-
"""历史标签记录格式、字段校验与 EXPLAIN 指标提取。"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from ggqo.plan import fusion_map

SCHEMA_VERSION = "v3"

REQUIRED_FIELDS = (
    "schema_version", "run_id", "timestamp", "stage", "query", "query_hash",
    "workload", "scale", "split", "config", "config_kind", "settings",
    "rep", "warm", "concurrency_group", "status", "error_class",
    "error_message", "exec_ms", "planning_ms", "plan_sha256", "gpu_nodes",
    "workers_planned", "workers_launched", "total_cost", "startup_cost",
    "peak_mib", "result_n", "result_hash", "fusion_groups", "node_timings",
    "transfer_bytes", "fallback_rows", "pinned_used", "managed_memory",
    "intra_overlap_ms", "fusion_map",
)

ALLOWED_STATUS = ("ok", "error", "timeout", "fallback")
ALLOWED_SPLIT = ("dev", "cal", "val", "test")


def query_hash(sql: str) -> str:
    text = " ".join(sql.split())
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("r%Y%m%dT%H%M%SZ")


def plan_fallback_rows(plan: dict) -> int:
    total = 0
    stack = [plan]
    while stack:
        node = stack.pop()
        stats = node.get("Fallback-stats")
        if stats:
            total += sum(int(x) for x in re.findall(r"depth\[\d+\]=(\d+)", str(stats)))
        stack.extend(node.get("Plans", []) or [])
    return total


def plan_pinned(plan: dict) -> bool:
    stack = [plan]
    while stack:
        node = stack.pop()
        if any("pinned" in str(key).lower() for key in node):
            return True
        stack.extend(node.get("Plans", []) or [])
    return False


def extract_metrics(plan: dict) -> dict:
    """从 EXPLAIN 提取可观察字段，保留外部采集指标的空值。"""
    return {
        "transfer_bytes": None,
        "fallback_rows": plan_fallback_rows(plan),
        "pinned_used": plan_pinned(plan),
        "managed_memory": None,
        "intra_overlap_ms": None,
        "fusion_map": fusion_map(plan),
    }


def build_record(**kwargs) -> dict:
    record = {field: kwargs.get(field) for field in REQUIRED_FIELDS}
    record["schema_version"] = SCHEMA_VERSION
    if record["timestamp"] is None:
        record["timestamp"] = datetime.now(timezone.utc).isoformat()
    return record


def validate_record(record: dict) -> list[str]:
    errors = []
    for field in REQUIRED_FIELDS:
        if field not in record:
            errors.append(f"missing field: {field}")
    if record.get("schema_version") != SCHEMA_VERSION:
        errors.append("schema_version mismatch")
    if record.get("status") not in ALLOWED_STATUS:
        errors.append(f"bad status: {record.get('status')}")
    if record.get("split") not in ALLOWED_SPLIT:
        errors.append(f"bad split: {record.get('split')}")
    if record.get("status") == "ok":
        if not isinstance(record.get("exec_ms"), (int, float)):
            errors.append("ok record needs exec_ms")
        if not record.get("plan_sha256"):
            errors.append("ok record needs plan_sha256")
    else:
        if not record.get("error_message"):
            errors.append("failed record needs error_message")
    return errors


def write_jsonl(path: Path, records: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(records)


def dump_schema(path: Path) -> None:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "required_fields": list(REQUIRED_FIELDS),
        "allowed_status": list(ALLOWED_STATUS),
        "allowed_split": list(ALLOWED_SPLIT),
        "field_notes": {
            "query_hash": "规范化 SQL 的 sha256",
            "settings": "非默认 GUC 的键值对",
            "plan_sha256": "计划结构指纹",
            "fusion_groups": "融合组列表",
            "node_timings": "逐节点计时，元素含 id/type/provider/ms/loops/rows",
            "concurrency_group": "并发组标识，单查询为 null",
            "transfer_bytes": "实测传输字节数，计划输出无法提供时为空",
            "fallback_rows": "Fallback-stats 各行之和",
            "pinned_used": "计划中出现 Pinned 字段",
            "managed_memory": "实际托管内存迁移证据，计划输出无法提供时为空",
            "intra_overlap_ms": "同一查询内执行区间的实测重叠时长，计划输出无法提供时为空",
            "fusion_map": "逻辑节点到融合物理单元的分组",
        },
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                    encoding="utf-8")
