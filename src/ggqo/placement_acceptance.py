"""按冻结指派归档规划、执行、正确性和阶段 6 耗时标签。"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

from .plan import placement_mismatches

_PLAN_ERROR = "query plan cannot satisfy pg_strom.device_map assignment: "
_SERVER_TIMEOUT = "canceling statement due to statement timeout"
_ZERO_LOOPS = "：没有执行次数"
_TEXT_STORAGE_ERROR = "datum is compressed or external"
_PARALLEL_PLANNING_SETTINGS = ("min_parallel_table_scan_size", "min_parallel_index_scan_size",
                               "parallel_setup_cost", "parallel_tuple_cost")


def _positive_number(value) -> bool:
    return type(value) in {int, float} and math.isfinite(value) and value > 0


def _timeout_milliseconds(gucs: dict, timeout_s: int) -> int | None:
    """依运行配置还原 PostgreSQL 的有效超时预算。"""
    value = str(gucs.get("statement_timeout", f"{timeout_s}s")).strip().strip("'\"")
    parts = re.fullmatch(r"(\d+)\s*(ms|s|min|h|d)?", value.lower())
    if not parts:
        return None
    magnitude, unit = parts.groups()
    timeout = int(magnitude) * {None: 1, "ms": 1, "s": 1000, "min": 60000,
                               "h": 3600000, "d": 86400000}[unit]
    return timeout or None


def _matches_preflight(preflight: dict, record: dict) -> bool:
    requested = record.get("requested", {})
    return (
        preflight.get("status") == "matched"
        and bool(preflight.get("plan_sha256"))
        and not preflight.get("error")
        and not preflight.get("mismatches")
        and (not record or (
            preflight.get("target_plan") == requested.get("target_plan")
            and preflight.get("gucs") == requested.get("gucs")
        ))
    )


def _proven_timeout(record: dict, error: str, timeout_ms: int | None) -> bool:
    timing = record.get("timing") or {}
    start, end = timing.get("explain_start_epoch_ns"), timing.get("explain_end_epoch_ns")
    return (
        record.get("status") == "timeout"
        and _SERVER_TIMEOUT in error
        and "[client timeout]" not in error
        and timing.get("explain_wall_ms") is None
        and type(start) is int and type(end) is int
        and timeout_ms is not None and end - start >= timeout_ms * 1_000_000
    )


def classify_placement(preflight: dict | None, record: dict | None,
                       result_matches_cpu: bool | None, timeout_s: int, *,
                       excluded: bool = False) -> dict:
    """分别核对规划、运行状态和结果。未观测到的维度保留空值。"""
    preflight, record = preflight or {}, record or {}
    requested = record.get("requested", {})
    actual = record.get("actual", {})
    target = requested.get("target_plan")
    logical_plan = actual.get("logical_plan")
    error = (record.get("error") or "").lower()
    result_match = result_matches_cpu if record.get("result") is not None else None
    plan_match, evidence = None, None
    if excluded:
        evidence = "static_exclusion"
        result_match = None
    elif _PLAN_ERROR in error or preflight.get("status") in {"planning_error", "rejected"}:
        plan_match, evidence = False, "plan_rejected"
    elif target and logical_plan and not logical_plan.get("unmapped"):
        plan_match = not placement_mismatches(target, logical_plan, actual["summary"], planned=True)
        evidence = "explain_analyze"
    elif _matches_preflight(preflight, record):
        plan_match, evidence = True, "matched_preflight"

    elapsed_lower_bound_ms = None
    constraints = record.get("constraints") or {}
    mismatches = constraints.get("mismatches") or []
    timeout_ms = _timeout_milliseconds(requested.get("gucs", {}), timeout_s)
    if excluded:
        exec_status = "STATIC_EXCLUSION"
    elif _PLAN_ERROR in error or (not record and plan_match is False):
        exec_status = "PLANNING_FAILED"
    elif not record:
        exec_status = "NOT_RUN"
    elif _proven_timeout(record, error, timeout_ms):
        elapsed_lower_bound_ms = timeout_ms
        seconds, millis = divmod(timeout_ms, 1000)
        exec_status = f"TIMEOUT_{seconds}S" if millis == 0 else "STATEMENT_TIMEOUT"
    elif "[client timeout]" in error:
        exec_status = "CLIENT_TIMEOUT"
    elif record.get("status") == "timeout":
        exec_status = "TIMEOUT_UNVERIFIED"
    elif _TEXT_STORAGE_ERROR in error:
        exec_status = "TEXT_STORAGE_ERROR"
    elif record.get("status") != "ok":
        exec_status = "EXECUTION_ERROR"
    elif record.get("fallback", {}).get("signal"):
        exec_status = "CPU_FALLBACK"
    elif (plan_match is True and result_match is True and mismatches
          and all(message.endswith(_ZERO_LOOPS) for message in mismatches)
          and any(node.get("actual_loops") == 0 for node in (actual.get("nodes") or ()))):
        exec_status = "SHORT_CIRCUIT"
    elif constraints.get("match") is True:
        exec_status = "COMPLETED"
    else:
        exec_status = "EXECUTION_MISMATCH"

    return {"plan_match": plan_match, "plan_evidence": evidence, "result_match": result_match,
            "exec_status": exec_status, "elapsed_lower_bound_ms": elapsed_lower_bound_ms}


def _read_rows(path: Path, identity: str) -> dict:
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row[identity]
            if key in rows:
                raise ValueError(f"{path} 存在重复记录 {key}")
            rows[key] = row
    return rows


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_identity(source_id: str, frozen: dict, case: dict, record: dict | None) -> tuple:
    query = frozen["query"]
    identity = query["bench"], str(query["id"]), query["sql_sha256"]
    if (case["bench"], str(case["query_id"]), case.get("sql_sha256", identity[2])) != identity or (
        case["arm"] != frozen["baseline_replay"]["arm"]
    ):
        raise ValueError(f"复验记录与冻结指派身份不一致 {source_id}")
    if record is not None:
        observed = record["query"]
        if (observed["bench"], str(observed["id"]), observed["sql_sha256"]) != identity:
            raise ValueError(f"运行记录的 SQL 身份与冻结指派不一致 {source_id}")
    targets = (case.get("target_plan"), (case.get("preflight") or {}).get("target_plan"),
               record["requested"].get("target_plan") if record is not None else None)
    if any(target is not None and target != frozen["requested"]["target_plan"] for target in targets):
        raise ValueError(f"复验执行的目标与冻结目标不一致 {source_id}")
    return identity


def _stage6_label(row: dict, record: dict | None) -> dict | None:
    if row["plan_match"] is not True or record is None or record.get("fallback", {}).get("signal"):
        return None
    timing = record.get("timing") or {}
    actual = record.get("actual") or {}
    result = record.get("result")
    elapsed = timing.get("explain_wall_ms")
    lower_bound = row["elapsed_lower_bound_ms"]
    if lower_bound is not None and record.get("fallback", {}).get("policy") != "off":
        return None
    if lower_bound is None and (row["result_match"] is not True or
                               row["exec_status"] not in {"COMPLETED", "SHORT_CIRCUIT"} or
                               not _positive_number(elapsed)):
        return None
    return {
        "schema": "ggqo.stage6.latency-label.v1",
        **{key: row[key] for key in ("source_run_id", "run_id", "record_source", "bench", "query_id", "arm",
                                    "sql_sha256", "db", "plan_match", "plan_evidence", "result_match", "exec_status")},
        "latency_observation": "right_censored" if lower_bound is not None else "measured",
        "latency_metric": "explain_analyze_wall_ms",
        "elapsed_ms": elapsed if lower_bound is None else None,
        "elapsed_lower_bound_ms": lower_bound,
        "planning_ms": timing.get("planning_ms"), "execution_ms": timing.get("execution_ms"),
        "plan_sha256": actual.get("plan_sha256") or (row.get("preflight") or {}).get("plan_sha256"),
        "result": result, "requested": record["requested"], "data_profile": row["data_profile"],
        "node_timings": [node for node in (actual.get("nodes") or ())
                         if (node.get("actual_loops") or 0) > 0],
    }


def _write_rows(path: Path, rows: Iterable[dict]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _storage_boundaries(directory: Path | None) -> dict:
    if directory is None:
        return {}
    probe_path = directory / "toast-inline-probe.json"
    plans_path = directory / "toast-placements.jsonl"
    probe = _read_json(probe_path)
    profile = probe["profile"]
    if (profile["beyond_page"] <= 0 or profile["max_info_bytes"] <= profile["page_bytes"]
            or "row is too big" not in probe["plain_insert_error"]):
        raise ValueError("文本静态排除须有页内上限和 PLAIN 写入失败的证据")
    return {
        source_id: {"kind": "text_not_inlineable", "relation": probe["relation"], "column": probe["column"],
                    "inline_probe": str(probe_path), "plan_review": str(plans_path),
                    "database": plan["database"], "historical_error": plan["historical_error"]}
        for source_id, plan in _read_rows(plans_path, "source_run_id").items()
        if plan["status"] == "planned" and plan.get("matching_unsupported_column") is True
    }


def _planning_boundary(preflight: dict, target: dict) -> dict | None:
    """记录同一指派的已复现限制，保留失败数和原规划口径。"""
    error = preflight.get("error") or ""
    workers = target.get("workers")
    planned = preflight.get("workers_planned")
    settings = preflight.get("gucs", {})
    if (preflight.get("status") == "rejected" and type(workers) is int and workers > 0
            and type(planned) is int and planned != workers and preflight.get("mismatches")
            and all("workers" in reason for reason in preflight["mismatches"])
            and all(settings.get(key) == "0" for key in _PARALLEL_PLANNING_SETTINGS)):
        return {"kind": "workers", "requested_workers": workers, "planned_workers": planned,
                "zero_parallel_settings": list(_PARALLEL_PLANNING_SETTINGS)}
    if (_PLAN_ERROR not in error or "The selected plan uses CPU" not in error):
        return None
    request = error.split(_PLAN_ERROR, 1)[1].splitlines()[0]
    kind, _, selector = request.partition(":")
    aliases, _, device = selector.partition("=")
    sides = [sorted(side.split(",")) for side in aliases.split("+")]
    if kind == "join" and len(sides) == 2 and device == "gpu/hash":
        input_aliases = sides[0]
    elif kind == "preagg" and len(sides) == 1 and device == "gpu":
        input_aliases = sides[0]
    else:
        return None
    input_join = next((op for op in target["operators"] if op["kind"] == "join" and op["device"] == "cpu"
                       and op.get("algorithm") == "nestloop" and op["aliases"] == input_aliases), None)
    if not input_join:
        return None
    return {"kind": kind, "request": request, "input": input_join}


def write_acceptance(frozen: Path, replay_from: Path, out: Path,
                     overlays: Iterable[Path] = (), *, storage_evidence: Path | None = None) -> dict:
    """以历史重放为基线，按冻结身份以复验日志更新总账。"""
    from .placement_audit import _cpu_results

    replay_from = Path(replay_from)
    full_replay = replay_from / "full-replay"
    incremental = replay_from / "incremental"
    chained = replay_from / "chained-input" / "checks"
    full_summary = _read_json(full_replay / "summary.json")
    historical = _read_json(incremental / "summary.json")
    frozen_sha256 = hashlib.sha256(frozen.read_bytes()).hexdigest()
    if full_summary.get("source_sha256") != frozen_sha256:
        raise ValueError("验收总账对应的冻结文件与原始重放不同")
    requests = _read_rows(frozen, "run_id")
    old_cases = _read_rows(incremental / "cases.jsonl", "source_run_id")
    if requests.keys() != old_cases.keys():
        raise ValueError("增量重放记录和冻结指派须逐一对应")
    if len(requests) != historical["attempted"]:
        raise ValueError("重放汇总和逐条记录的指派数不同")
    storage_limits = _storage_boundaries(storage_evidence)
    if storage_limits.keys() - requests.keys():
        raise ValueError("文本存储证据包含冻结集合之外的指派")
    cpu_results = _cpu_results(Path(full_summary["cpu_source"]))
    run_files = [full_replay / "records.jsonl", chained / "records.jsonl"]
    timeout_s = int(full_summary["statement_timeout_s"])
    selected = {source_id: (case, incremental, timeout_s) for source_id, case in old_cases.items()}
    overlays = tuple(Path(directory) for directory in overlays)
    for directory in overlays:
        overwrite = _read_rows(directory / "cases.jsonl", "source_run_id")
        if overwrite.keys() - requests.keys():
            raise ValueError(f"复验包含冻结集合之外的指派 {directory}")
        overlay_summary = _read_json(directory / "summary.json")
        if overlay_summary.get("source_sha256", frozen_sha256) != frozen_sha256:
            raise ValueError(f"复验与总账使用不同冻结文件 {directory}")
        overlay_records = directory / "records.jsonl"
        if overlay_records.is_file():
            run_files.append(overlay_records)
        overlay_timeout = int(overlay_summary.get("statement_timeout_s", timeout_s))
        selected.update((source_id, (case, directory, overlay_timeout)) for source_id, case in overwrite.items())

    records = {}
    for source in run_files:
        for run_id, record in _read_rows(source, "run_id").items():
            previous = records.get(run_id)
            if previous is not None and previous[0] != record:
                raise ValueError(f"运行标识对应了不同证据 {run_id}")
            records[run_id] = (record, source)

    rows, labels = [], []
    for source_id, original in requests.items():
        case, case_dir, case_timeout = selected[source_id]
        run_id = case.get("run_id")
        record, record_source = records.get(run_id, (None, None))
        if run_id and record is None:
            raise ValueError(f"指派引用了缺失的运行记录 {source_id} {run_id}")
        bench, query_id, sql_hash = _validate_identity(source_id, original, case, record)
        preflight = case.get("preflight")
        result = record.get("result") if record else None
        expected = cpu_results.get((bench, query_id, sql_hash))
        result_match = result == expected if result is not None and expected is not None else None
        excluded = case["outcome"] == "proven_infeasible"
        if excluded and (record is not None or not case.get("evidence")):
            raise ValueError(f"排除记录须有证据且不附执行结果 {source_id}")
        verdict = classify_placement(preflight, record, result_match, case_timeout, excluded=excluded)
        original_db = original["query"]["db"]
        db = record["query"]["db"] if record is not None else case.get("database", original_db)
        storage_limit = storage_limits.get(source_id)
        if storage_limit and (verdict["exec_status"] != "TEXT_STORAGE_ERROR"
                              or verdict["plan_match"] is not True
                              or storage_limit["database"] != db
                              or storage_limit["historical_error"] != old_cases[source_id].get("error")):
            raise ValueError(f"文本存储证据与原库复验的指派不符 {source_id}")
        row = {
            "schema": "ggqo.stage5.acceptance-case.v1", "source_run_id": source_id, "run_id": run_id,
            "record_source": str(record_source) if record_source is not None else None,
            "bench": bench, "query_id": query_id, "sql_sha256": sql_hash, "arm": case["arm"], "db": db,
            "evidence_dir": str(case_dir), "original_outcome": old_cases[source_id]["outcome"],
            "outcome": case["outcome"], "data_profile": case.get("data_profile", "original" if db == original_db else db),
            "preflight": preflight, "error": case.get("error"), "target_plan": original["requested"]["target_plan"],
            "boundary": case.get("boundary") or (_planning_boundary(preflight or {}, original["requested"]["target_plan"])
                                                  if verdict["plan_match"] is False else None),
            "exclusion_evidence": case.get("evidence") if excluded else storage_limit,
            "acceptance_bucket": "STATIC_EXCLUSION" if excluded or storage_limit else verdict["exec_status"],
            **verdict,
        }
        rows.append(row)
        label = _stage6_label(row, record)
        if label is not None:
            labels.append(label)

    statuses = Counter(row["exec_status"] for row in rows)
    buckets = Counter(row["acceptance_bucket"] for row in rows)
    eligible = len(rows) - statuses["STATIC_EXCLUSION"]
    matched = sum(row["plan_match"] is True for row in rows)
    mismatched = sum(row["plan_match"] is False for row in rows)
    mismatched_results = sum(row["result_match"] is False for row in rows)
    checked_results = sum(row["result_match"] is not None for row in rows)
    threshold = historical["threshold"]
    rate = matched / eligible if eligible else None
    text_matched = sum(row["exec_status"] == "TEXT_STORAGE_ERROR" and row["plan_match"] is True for row in rows)
    without_text = eligible - statuses["TEXT_STORAGE_ERROR"]
    eligible_rows = [row for row in rows if row["acceptance_bucket"] != "STATIC_EXCLUSION"]
    eligible_matched = sum(row["plan_match"] is True for row in eligible_rows)
    eligible_mismatched = sum(row["plan_match"] is False for row in eligible_rows)
    eligible_rate = eligible_matched / len(eligible_rows) if eligible_rows else None
    per_query = {}
    for row in rows:
        key = f"{row['bench']}:{row['query_id']}"
        counts = per_query.setdefault(key, Counter())
        counts["attempted"] += 1
        static = row["acceptance_bucket"] == "STATIC_EXCLUSION"
        counts["static_exclusions"] += int(static)
        counts["plan_matched"] += int(not static and row["plan_match"] is True)
        counts["strict_verified"] += int(not static and row["outcome"] == "verified")
    for counts in per_query.values():
        denominator = counts["attempted"] - counts["static_exclusions"]
        counts["denominator"] = denominator
        counts["plan_match_rate"] = counts["plan_matched"] / denominator if denominator else None
        counts["strict_match_rate"] = counts["strict_verified"] / denominator if denominator else None
    query_gate = Counter(
        "no_eligible_targets" if value["denominator"] == 0 else
        "passed" if value["plan_match_rate"] >= threshold else "below_threshold"
        for value in per_query.values()
    )
    summary = {
        "schema": "ggqo.stage5.acceptance.v1", "frozen_source": str(frozen),
        "frozen_source_sha256": frozen_sha256, "baseline_replay": str(replay_from),
        "overlays": [str(directory) for directory in overlays], "attempted": len(rows),
        "static_exclusions": buckets["STATIC_EXCLUSION"], "exec_status_counts": dict(statuses),
        "acceptance_bucket_counts": dict(buckets),
        "static_exclusion_breakdown": {"original_gpu_aggregation": statuses["STATIC_EXCLUSION"],
                                       "text_not_inlineable": len(storage_limits)},
        "historical_strict": {key: historical[key] for key in ("verified", "feasible_denominator", "pass_rate")},
        "planning": {
            "matched": matched, "mismatched": mismatched, "unverified": eligible - matched - mismatched,
            "denominator": eligible, "match_rate": rate, "threshold": threshold,
            "passed": rate is not None and rate >= threshold,
        },
        "planning_without_text_storage_errors": {
            "matched": matched - text_matched, "denominator": without_text,
            "match_rate": (matched - text_matched) / without_text if without_text else None,
        },
        "eligible_planning": {
            "matched": eligible_matched, "mismatched": eligible_mismatched, "denominator": len(eligible_rows),
            "unverified": len(eligible_rows) - eligible_matched - eligible_mismatched,
            "match_rate": eligible_rate, "threshold": threshold,
            "passed": eligible_rate is not None and eligible_rate >= threshold,
        },
        "correctness": {"checked": checked_results, "matched": checked_results - mismatched_results,
                        "mismatched": mismatched_results,
                        "match_rate": (checked_results - mismatched_results) / checked_results if checked_results else None},
        "stage6_labels": dict(Counter(label["latency_observation"] for label in labels)),
        "per_query": per_query, "per_query_gate": dict(query_gate),
    }
    out.mkdir(parents=True, exist_ok=False)
    _write_rows(out / "cases.jsonl", rows)
    _write_rows(out / "stage6-labels.jsonl", labels)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary
