"""将独占查询窗口内的 Nsight CUDA 传输事件关联到运行记录。"""
from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from itertools import islice
from pathlib import Path

from .intervals import activity_segments
from .record import SCHEMA


_COPY_KINDS = {
    "explicit_h2d": "CUDA_MEMCPY_KIND_HTOD",
    "explicit_d2h": "CUDA_MEMCPY_KIND_DTOH",
    "managed_h2d": "CUDA_MEMCPY_KIND_UVM_HTOD",
    "managed_d2h": "CUDA_MEMCPY_KIND_UVM_DTOH",
}


def _window(record: dict) -> tuple[int, int]:
    for timing in (record.get("timing", {}), record.get("pilot", {})):
        if not isinstance(timing, dict):
            continue
        start = timing.get("explain_start_epoch_ns")
        end = timing.get("explain_end_epoch_ns")
        if type(start) is int and type(end) is int and 0 < start < end:
            return start, end
    raise ValueError("运行记录缺少有效的实测 EXPLAIN 时间窗口")


def _copy_summary(rows: list) -> dict:
    end = 0
    active = 0
    for row in sorted(rows, key=lambda item: item["start"]):
        active += max(0, row["end"] - max(end, row["start"]))
        end = max(end, row["end"])
    return {
        "event_count": len(rows),
        "bytes": sum(row["bytes"] for row in rows),
        "active_ms": active / 1_000_000,
    }


def _cuda_overlap(kernels: list, transfers: list) -> list[dict]:
    devices = sorted({row["deviceId"] for row in kernels + transfers})
    overlap = []
    for device_id in devices:
        kernel_intervals = [(row["start"], row["end"]) for row in kernels if row["deviceId"] == device_id]
        transfer_intervals = [(row["start"], row["end"]) for row in transfers if row["deviceId"] == device_id]
        kernel_active = kernel_overlap = transfer_overlap = max_kernels = 0
        for duration, (kernel_count, transfer_count) in activity_segments(kernel_intervals, transfer_intervals):
            if kernel_count:
                kernel_active += duration
                max_kernels = max(max_kernels, kernel_count)
                if kernel_count > 1:
                    kernel_overlap += duration
                if transfer_count:
                    transfer_overlap += duration
        overlap.append({
            "device_id": device_id,
            "kernel_active_ms": kernel_active / 1_000_000,
            "kernel_overlap_ms": kernel_overlap / 1_000_000,
            "kernel_host_device_transfer_overlap_ms": transfer_overlap / 1_000_000,
            "max_active_kernels": max_kernels,
        })
    return overlap


def summarize_transfer_trace(path: Path, record: dict, gpu_service_pid: int) -> dict:
    """读取实际轨迹事件，调用方应使用独占的 GPU 服务查询窗口。"""
    if record.get("schema") != SCHEMA:
        raise ValueError(f"运行记录须使用 {SCHEMA}")
    if record.get("resources", {}).get("query_concurrency"):
        raise ValueError("并发组的共享 GPU 服务轨迹需要查询级标识才能分别归因")
    if (record.get("status") != "ok" or not record["constraints"]["match"]
            or record["fallback"]["signal"] or not record["actual"]["summary"].get("gpu_executed_nodes")):
        raise ValueError("需要实际执行 GPU 节点、匹配约束且没有回退的成功记录")
    wall_start, wall_end = _window(record)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        anchor = db.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchall()
        if len(anchor) != 1 or type(anchor[0][0]) is not int:
            raise ValueError("轨迹缺少唯一的 UTC 起始时间")
        start, end = wall_start - anchor[0][0], wall_end - anchor[0][0]
        if start < 0:
            raise ValueError("实测窗口早于轨迹起始时间")
        capture_end = db.execute(
            "SELECT d.timestamp FROM DIAGNOSTIC_EVENT d "
            "JOIN ENUM_DIAGNOSTIC_TIMESTAMP_SOURCE source ON source.id = d.timestampType "
            "WHERE d.text = 'Profiling has stopped.' AND source.name = 'TargetTimestamp'",
        ).fetchall()
        stopped = capture_end[0][0] if len(capture_end) == 1 else None
        if stopped is not None and end > stopped:
            raise ValueError("轨迹在实测 EXPLAIN 窗口结束前已经停止")

        processes = db.execute("SELECT globalPid, name FROM PROCESSES WHERE pid = ?", (gpu_service_pid,)).fetchall()
        if len(processes) != 1 or processes[0]["name"] != "postgres":
            raise ValueError("Nsight 轨迹中找不到唯一的 PostgreSQL GPU 服务进程")
        process = processes[0]["globalPid"]
        kernels = db.execute(
            "SELECT deviceId, start, end FROM CUPTI_ACTIVITY_KIND_KERNEL "
            "WHERE globalPid = ? AND start < ? AND end > ?", (process, end, start),
        ).fetchall()
        complete_kernels = [row for row in kernels if start <= row["start"] <= row["end"] <= end]
        if not complete_kernels:
            raise ValueError("该服务进程在实测窗口内没有完整的 CUDA 内核记录")

        kinds = {row["name"]: row["id"] for row in db.execute("SELECT id, name FROM ENUM_CUDA_MEMCPY_OPER")}
        if not all(kind in kinds for kind in _COPY_KINDS.values()):
            raise ValueError("轨迹缺少显式复制或托管内存迁移的标识")
        label_by_kind = {kinds[kind]: label for label, kind in _COPY_KINDS.items()}
        events = db.execute(
            "SELECT start, end, bytes, deviceId, copyKind, migrationCause FROM CUPTI_ACTIVITY_KIND_MEMCPY "
            "WHERE globalPid = ? AND start < ? AND end > ? AND copyKind IN (?, ?, ?, ?)",
            (process, end, start, *label_by_kind),
        ).fetchall()
        causes = {
            row["id"]: row["label"]
            for row in db.execute("SELECT id, label FROM ENUM_CUDA_UNIF_MEM_MIGRATION")
        }
        diagnostics = db.execute(
            "SELECT d.globalPid, COALESCE(severity.name, 'UnknownLevel') AS severity, d.text "
            "FROM DIAGNOSTIC_EVENT d LEFT JOIN ENUM_DIAGNOSTIC_SEVERITY_LEVEL severity ON severity.id = d.severity "
            "WHERE d.globalPid = ? OR d.globalPid IS NULL OR d.globalPid <= 0 ORDER BY d.timestamp",
            (process,),
        ).fetchall()

    complete_events = [row for row in events if start <= row["start"] <= row["end"] <= end]
    crossing = len(events) - len(complete_events)
    kernel_crossing = len(kernels) - len(complete_kernels)
    grouped = {label: [] for label in _COPY_KINDS}
    migrations = {}
    for row in complete_events:
        label = label_by_kind[row["copyKind"]]
        grouped[label].append(row)
        if label.startswith("managed_"):
            cause = causes.get(row["migrationCause"], "Unknown")
            migrations.setdefault(cause, []).append(row)
    process_warnings = [
        dict(row) for row in diagnostics
        if row["globalPid"] == process and row["severity"] in {"Warning", "Error", "UnknownLevel"}
    ]
    session_diagnostics = [dict(row) for row in diagnostics if row["globalPid"] != process]
    return {
        "source": "nsight_systems_cuda_activity",
        "trace": str(path),
        "scope": "isolated_gpu_service_explain_window",
        "gpu_service_pid": gpu_service_pid,
        "global_pid": process,
        "explain_start_epoch_ns": wall_start,
        "explain_end_epoch_ns": wall_end,
        "status": "partial" if stopped is None or crossing or kernel_crossing or process_warnings else "observed",
        "device_ids": sorted({row["deviceId"] for row in complete_kernels}),
        "kernel_event_count": len(complete_kernels),
        "capture_covers_window": stopped is not None,
        "transfer_events_crossing_window": crossing,
        "kernel_events_crossing_window": kernel_crossing,
        "transfers": {label: _copy_summary(rows) for label, rows in grouped.items()},
        "host_device_transfers": _copy_summary(complete_events),
        "within_query_cuda_overlap": _cuda_overlap(complete_kernels, complete_events),
        "managed_by_cause": {cause: _copy_summary(rows) for cause, rows in migrations.items()},
        "process_diagnostics": process_warnings,
        "session_diagnostics": session_diagnostics,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path, help="Nsight 导出的 SQLite 文件")
    parser.add_argument("--record", required=True, type=Path, help="统一运行记录 JSONL")
    parser.add_argument("--record-line", type=int, default=1)
    parser.add_argument("--gpu-service-pid", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.record_line < 1 or args.gpu_service_pid < 1:
        parser.error("记录行号和 GPU 服务 PID 须为正整数")
    try:
        with args.record.open(encoding="utf-8") as handle:
            line = next(islice(handle, args.record_line - 1, None), None)
        if line is None:
            raise ValueError("输入记录不存在请求的行号")
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError("输入行须为运行记录对象")
        resources = record.setdefault("resources", {})
        if "gpu_transfer_trace" in resources:
            raise ValueError("输入记录已包含 GPU 传输轨迹")
        resources["gpu_transfer_trace"] = summarize_transfer_trace(args.trace, record, args.gpu_service_pid)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False)
            handle.write("\n")
    except (OSError, sqlite3.Error, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
