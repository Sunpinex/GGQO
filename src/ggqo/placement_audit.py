"""复验冻结的算子指派并保存规划候选及逐维结果。"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from .baseline_coverage import query_file
from .baselines import preflight_placement, write_json
from .config import guc_prelude, load_env_fixed
from .db import explain_json
from .plan import logical_plan, partition_scan_aliases, summarize, target_device_map
from .record import append_jsonl
from .runner import execution_gucs, record_succeeded, run_case
from .splits import assert_allowed

DIMENSIONS = ("structure", "direction", "algorithm", "device", "workers")
_NOTICE = "NOTICE:  GGQO_DEVICE_AUDIT "
_REJECTION = "query plan cannot satisfy pg_strom.device_map assignment: "
_JOIN_PATHS = {"NestLoop": "nestloop", "MergeJoin": "merge", "HashJoin": "hash"}
_HARD_PREAGG_GATES = {"preagg_grouping_sets_unsupported", "preagg_grouping_and_distinct_unsupported",
                      "preagg_aggregate_signature_unsupported", "preagg_required_signature_unsupported"}


def frozen_requests(source: Path, bench: str | None, queries: list[str],
                    arms: list[str]) -> list[dict]:
    requested_queries = {tuple(query.split("/", 1)) for query in queries}
    requested_arms = set(arms)
    selected = []
    identities = set()
    with source.open(encoding="utf-8") as stream:
        for record in map(json.loads, stream):
            query = record["query"]
            arm = record["baseline_replay"]["arm"]
            name = f"{query['bench']}:{query['id']}"
            if ((bench and query["bench"] != bench)
                or (requested_queries and (name,) not in requested_queries and (name, arm) not in requested_queries)
                or (requested_arms and arm not in requested_arms)):
                continue
            identity = name, arm
            if identity in identities or not record["requested"].get("target_plan"):
                raise ValueError(f"重复或无目标的冻结指派 {name} {arm}")
            identities.add(identity)
            selected.append(record)
    matched_queries = identities | {(name,) for name, _ in identities}
    if not selected or requested_queries - matched_queries:
        raise ValueError("查询筛选在冻结记录中缺少匹配项")
    return selected


def requested_sql(env, splits: dict, record: dict) -> str:
    query = record["query"]
    bench, query_id = query["bench"], query["id"]
    assert_allowed(splits, bench, query_id)
    source = query_file(Path(env.repo_root), bench, query_id)
    sql = source.read_text(encoding="utf-8")
    if hashlib.sha256(sql.encode("utf-8")).hexdigest() != query["sql_sha256"]:
        raise ValueError(f"冻结 SQL 已变更 {source}")
    return sql


def _aliases(aliases, parents):
    return tuple(sorted({parents.get(alias, alias) for alias in aliases}))


def _sides(operator, parents):
    return tuple(_aliases(side, parents) for side in operator.get("input_aliases", ()))


def _combine(values):
    if False in values:
        return False
    return True if values and None not in values else None


def measure_dimensions(target: dict, observed: dict, workers: int, parents: dict) -> dict:
    """独立核对结构、方向、算法、设备和 worker，缺少证据时保留空值。"""
    measurements = {name: [] for name in DIMENSIONS}
    observed_by_key = {}
    for operator in observed["operators"]:
        key = operator["kind"], tuple(operator["scope"]), _aliases(operator["aliases"], parents)
        observed_by_key.setdefault(key, []).append(operator)
    absent = None if observed["unmapped"] else False
    for operator in target["operators"]:
        key = operator["kind"], tuple(operator["scope"]), tuple(operator["aliases"])
        matches = observed_by_key.get(key, ())
        # Partition siblings have the same logical scan identity.
        multiple_partitions = operator["kind"] == "scan" and all(
            "partition_parent_alias" in match for match in matches
        )
        if operator.get("device") in {"cpu", "gpu"}:
            matched_device = ((len(matches) == 1 or multiple_partitions)
                              and all(p["device"] == operator["device"] for p in matches))
            measurements["device"].append(matched_device if matches else absent)
        if "input_aliases" in operator:
            target_sides = _sides(operator, {})
            observed_sides = [_sides(match, parents) for match in matches]
            measurements["structure"].append(
                any(sorted(sides) == sorted(target_sides) for sides in observed_sides)
                if matches else absent
            )
            measurements["direction"].append(target_sides in observed_sides if matches else absent)
        if "algorithm" in operator:
            measurements["algorithm"].append(
                all(match.get("algorithm") == operator["algorithm"] for match in matches)
                if matches else absent
            )
    if "workers" in target:
        measurements["workers"].append(workers == target["workers"])
    return {f"{name}_ok": _combine(values) for name, values in measurements.items()}


def _audit_events(stderr: str) -> list[dict]:
    return [json.loads(line[len(_NOTICE):]) for line in stderr.splitlines() if line.startswith(_NOTICE)]


def _matching_path(path: dict, event: dict, requested_algorithm: str | None) -> bool:
    target = event["target"]
    if target["device"] in {"cpu", "gpu"} and path["is_gpu"] != (target["device"] == "gpu"):
        return False
    if target.get("outer_relids") and (
        path.get("outer_relids"), path.get("inner_relids")
    ) != (target["outer_relids"], target["inner_relids"]):
        return False
    algorithm = path.get("algorithm") or _JOIN_PATHS.get(path["pathtype"])
    return not requested_algorithm or requested_algorithm == algorithm


def attribute_failure(record: dict, target: dict, dimensions: dict, events: list[dict],
                      observed: dict | None, parents: dict) -> dict:
    """把当前首个差异定位到冻结目标，保留原来被拒的指令。"""
    error = record["baseline_replay"].get("error") or ""
    if _REJECTION not in error:
        return {"bucket": None}
    historical = error.split(_REJECTION, 1)[1].splitlines()[0]
    if not observed:
        return {"bucket": "unresolved", "historical_request": historical}
    if dimensions.get("structure_ok") is True and dimensions.get("device_ok") is True and (
        dimensions.get("direction_ok") is False or dimensions.get("workers_ok") is False
    ) and dimensions.get("algorithm_ok") is not False:
        return {"bucket": "D", "historical_request": historical, "evidence": "structure_and_devices_match"}
    requested = next((operator for operator in target["operators"] if False in measure_dimensions(
        {"operators": [operator]}, observed, 0, parents
    ).values()), None)
    if requested is None:
        bucket = "unresolved" if False in dimensions.values() else "no_observed_operator_mismatch"
        return {"bucket": bucket, "historical_request": historical}
    kind, aliases = requested["kind"], set(requested["aliases"])
    filtered = [event for event in events if event["kind"] == kind
                and set(event["target"]["aliases"]) == aliases]
    selector = "+".join(",".join(side) for side in requested.get("input_aliases", [requested["aliases"]]))
    request = filtered[0]["target"]["request"] if filtered else f"{kind}:{selector}={requested['device']}"
    algorithm = requested.get("algorithm")
    generated = [event["path"] for event in filtered
                 if event["event"] == "candidate" and _matching_path(event["path"], event, algorithm)]
    snapshots = {tuple(event["relids"]): event for event in filtered if event["event"] == "paths"}
    retained = [path for event in snapshots.values()
                for path in event["pathlist"] + event["partial_pathlist"]
                if _matching_path(path, event, algorithm)]
    gates = sorted({event["reason"] for event in filtered if event["event"] == "gate"})
    facts = dict(request=request, generated_candidates=len(generated),
                 retained_candidates=len(retained), gates=gates, historical_request=historical)
    if not retained and snapshots:
        seen_earlier = any(_matching_path(path, event, algorithm) for event in filtered
                           if event["event"] == "paths"
                           for path in event["pathlist"] + event["partial_pathlist"])
        if generated or seen_earlier:
            return {**facts, "bucket": "B", "evidence": "candidate_absent_from_last_snapshot"}
    if retained:
        child = kind in {"scan", "join"} and any(
            op["kind"] == "join" and aliases < set(_aliases(op["aliases"], parents))
            for op in observed["operators"] if op["scope"] == requested["scope"]
        )
        return {**facts, "bucket": "C" if child else "B",
                "evidence": "retained_input_not_used" if child else "retained_path_not_selected"}
    if not generated and requested.get("device") == "gpu":
        if (kind == "join" and algorithm == "merge") or (
            kind == "preagg" and _HARD_PREAGG_GATES.intersection(gates)
        ):
            return {**facts, "bucket": "A", "evidence": "unsupported_gpu_operator"}
        if kind == "preagg" and "preagg_missing_serial_gpu_input" in gates:
            return {**facts, "bucket": "C", "evidence": "preaggregation_cannot_reuse_required_input"}
        if kind == "join" and any(gate in gates for gate in (
            "join_missing_serial_gpu_outer", "join_tuple_outer_requires_base_inner_join",
        )):
            return {**facts, "bucket": "C", "evidence": "parent_join_cannot_consume_required_input"}
    return {**facts, "bucket": "unresolved"}


def inspect_request(env, record: dict, sql: str, gucs: dict, target: dict) -> dict:
    query = record["query"]
    settings = execution_gucs("native", gucs, target)
    settings.update({"client_min_messages": "notice", "pg_strom.device_map_audit": "on",
                     "pg_strom.device_map_audit_explain": "on"})
    root, observed, parents = None, None, {}
    dimensions = {f"{dimension}_ok": None for dimension in DIMENSIONS}
    error = None
    try:
        document, response = explain_json(
            env, env.databases[query["bench"]], sql,
            guc_prelude(settings, env.statement_timeout_s), analyze=False,
        )
    except RuntimeError as exc:
        stderr = str(exc)
        error = "\n".join(line for line in stderr.splitlines() if not line.startswith(_NOTICE))
    else:
        stderr = response.err
        root = document["Plan"]
        parents = partition_scan_aliases(stderr)
        observed = logical_plan(root, parents)
        workers = summarize(root, observed)["workers_planned"]
        dimensions = measure_dimensions(target, observed, workers, parents)
    events = _audit_events(stderr)
    return {
        "query": {k: v for k, v in query.items() if k != "sql"},
        "database": env.databases[query["bench"]],
        "arm": record["baseline_replay"]["arm"], "source_run_id": record["run_id"],
        "target_plan": target, "gucs": settings, "dimensions": dimensions,
        "original_error": record["baseline_replay"].get("error"), "error": error,
        "attribution": attribute_failure(record, target, dimensions, events, observed, parents),
        "plan": root, "events": events,
    }


def _audit_summary(rows: list[dict]) -> dict:
    failures = [row for row in rows if row["attribution"]["bucket"] is not None]

    def counts(records):
        return {dimension: dict(Counter(
            {True: "matched", False: "different", None: "unavailable"}[
                row["dimensions"][f"{dimension}_ok"]] for row in records
        )) for dimension in DIMENSIONS}

    return {
        "attempted": len(rows), "planning_observed": sum(row["plan_observed"] for row in rows),
        "candidate_trace_observed": sum(row["trace_observed"] for row in rows),
        "dimensions": counts(rows), "prior_planning_failures": len(failures),
        "prior_planning_failure_dimensions": counts(failures),
        "buckets": dict(Counter(row["attribution"]["bucket"] for row in failures)),
    }


def audit(env, splits: dict, source: Path, out: Path, bench: str | None,
          queries: list[str], arms: list[str]) -> bool:
    records = frozen_requests(source, bench, queries, arms)
    out.mkdir(parents=True, exist_ok=False)
    env = replace(env, warmup=False)
    rows = []
    for index, record in enumerate(records, 1):
        sql = requested_sql(env, splits, record)
        request = record["requested"]
        row = inspect_request(env, record, sql, request["gucs"], request["target_plan"])
        append_jsonl(out / "candidates.jsonl", row)
        rows.append({"plan_observed": row["plan"] is not None, "trace_observed": bool(row["events"]),
                     "dimensions": row["dimensions"], "attribution": row["attribution"]})
        if index == 1 and not row["events"]:
            break
        if index == 1 or index % 25 == 0:
            print(f"已记录 {index}/{len(records)} 套规划诊断", flush=True)
    summary = _audit_summary(rows)
    write_json(out / "summary.json", {
        "schema": "ggqo.stage5.placement-audit.v1", "source": str(source),
        "databases": {name: env.databases[name] for name in sorted({row["query"]["bench"] for row in records})},
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), **summary,
    })
    if len(rows) == len(records):
        exclusions = _proven_exclusions(out, source)
        write_json(out / "capability-mask.json", capability_mask(records, exclusions))
    return all(row["trace_observed"] for row in rows) and len(rows) == len(records)


def strict_request(record: dict, level: int) -> tuple[dict, dict] | None:
    """逐级启用结构和方向、算法、设备及并行度。"""
    requested = record["requested"]
    original = requested["target_plan"]
    operators = []
    for source in original["operators"]:
        if source["scope"]:
            raise ValueError("冻结指派仅支持顶层查询块")
        operator = {k: v for k, v in source.items() if k != "scope"}
        if level < 3:
            if operator["kind"] != "join":
                continue
            operator["device"] = "any"
        if level == 1:
            operator.pop("algorithm", None)
            operator.pop("build_aliases", None)
        operators.append(operator)
    if not operators:
        return None
    target = {"schema": original["schema"], "operators": operators}
    if level == 4 and "workers" in original:
        target["workers"] = original["workers"]
    directed = any(op["kind"] == "join" and "input_aliases" in op for op in operators)
    spec, normalized = target_device_map(target, exact_join_order=directed, hard_prune=True)
    ignored = {"pg_strom.device_map", "pg_strom.device_map_workers", "max_parallel_workers_per_gather",
               "parallel_setup_cost", "parallel_tuple_cost", "statement_timeout"}
    gucs = {name: value for name, value in requested["gucs"].items() if name not in ignored}
    escaped = spec.replace("\\", "\\\\").replace("'", "''")
    gucs.update({"pg_strom.device_map": f"E'{escaped}'",
                 "pg_strom.device_map_hard_prune": "on",
                 "pg_strom.device_map_exact_join_order": "on" if directed else "off"})
    if "workers" in normalized:
        workers = normalized["workers"]
        gucs["pg_strom.device_map_workers"] = str(workers)
        if workers > 0:
            gucs["min_parallel_table_scan_size"] = "0"
            gucs["min_parallel_index_scan_size"] = "0"
    return normalized, gucs


def _cpu_results(source: Path) -> dict:
    results = {}
    with source.open(encoding="utf-8") as stream:
        for record in map(json.loads, stream):
            if record["requested"]["mode"] != "cpu" or not record_succeeded(record):
                continue
            query = record["query"]
            key = query["bench"], query["id"], query["sql_sha256"]
            digest = record["result"]
            if digest is not None and results.setdefault(key, digest) != digest:
                raise ValueError(f"冻结纯 CPU 参考不一致 {key[0]} {key[1]}")
    return results


def _proven_exclusions(directory: Path | None, source: Path) -> dict:
    if directory is None:
        return {}
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if hashlib.sha256(source.read_bytes()).hexdigest() != summary["source_sha256"]:
        raise ValueError("候选诊断使用了不同的冻结分母")
    direct = {}
    preaggregations = {}
    with (directory / "candidates.jsonl").open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            evidence = row["attribution"]
            if evidence["bucket"] != "A":
                required = next((event for event in row["events"] if event["event"] == "gate"
                                 and event.get("reason") == "preagg_required_signature_unsupported"), None)
                if required:
                    evidence = {"bucket": "A", "evidence": "required_gpu_aggregate_signature_missing",
                                "request": required["target"]["request"], "gates": [required["reason"]]}
            if evidence["bucket"] != "A":
                continue
            run_id = row["source_run_id"]
            direct[run_id] = evidence
            if evidence["request"].startswith("preagg:") and _HARD_PREAGG_GATES.intersection(evidence["gates"]):
                preaggregations[row["query"]["sql_sha256"], evidence["request"]] = evidence, run_id
    # The aggregate signature and grouping sets belong to the SQL. The same
    # logical GPU pre-aggregation stays unsupported across its join-tree choices.
    for record in frozen_requests(source, None, [], []):
        run_id = record["run_id"]
        if run_id in direct:
            continue
        sql_hash = record["query"]["sql_sha256"]
        for operator in record["requested"]["target_plan"]["operators"]:
            if operator["kind"] != "preagg" or operator["device"] != "gpu" or operator["scope"]:
                continue
            rule = "preagg:" + ",".join(operator["aliases"]) + "=gpu"
            proven = preaggregations.get((sql_hash, rule))
            if proven:
                evidence, origin = proven
                direct[run_id] = {**evidence, "shared_evidence_run_id": origin}
                break
    return direct


def capability_mask(records: list[dict], exclusions: dict) -> dict:
    queries = {}
    for record in records:
        evidence = exclusions.get(record["run_id"])
        if evidence is None or not evidence["request"].startswith("preagg:"):
            continue
        query = record["query"]
        entry = queries.setdefault(query["sql_sha256"], {"gpu_preaggregation": False, "evidence": []})
        entry["evidence"].append({"bench": query["bench"], "query_id": query["id"],
                                  "arm": record["baseline_replay"]["arm"], "source_run_id": record["run_id"],
                                  "shared_evidence_run_id": evidence.get("shared_evidence_run_id"),
                                  "request": evidence["request"], "gates": evidence["gates"]})
    return {"schema": "ggqo.stage5.capability-mask.v1", "queries": queries}


def strict_replay(env, splits: dict, source: Path, cpu_source: Path, out: Path, bench: str | None,
                  queries: list[str], arms: list[str], level: int, audit_directory: Path | None,
                  statement_timeout_s: int) -> bool:
    from .placement_acceptance import classify_placement

    records = frozen_requests(source, bench, queries, arms)
    cpu_results = _cpu_results(cpu_source)
    exclusions = _proven_exclusions(audit_directory, source) if level >= 3 else {}
    metadata = load_env_fixed(env.env_fixed_path)
    env = replace(env, warmup=False, statement_timeout_s=statement_timeout_s)
    out.mkdir(parents=True, exist_ok=False)
    if audit_directory is not None and level >= 3:
        write_json(out / "capability-mask.json", capability_mask(records, exclusions))
    counts = Counter()
    execution_statuses = Counter()
    plan_matches = Counter()
    per_query: dict[str, Counter] = {}
    for index, source_record in enumerate(records, 1):
        query = source_record["query"]
        identity = query["bench"], query["id"], query["sql_sha256"]
        arm = source_record["baseline_replay"]["arm"]
        request = strict_request(source_record, level)
        case = {"bench": query["bench"], "query_id": query["id"], "sql_sha256": query["sql_sha256"],
                "arm": arm, "source_run_id": source_record["run_id"], "level": level,
                "statement_timeout_s": statement_timeout_s, "database": env.databases[query["bench"]]}
        evidence = exclusions.get(source_record["run_id"])
        planned, record, result_correct = None, None, None
        if request is None:
            outcome = "not_applicable"
        elif evidence is not None:
            # Preserve the original identity and target for the capability handoff.
            outcome = "proven_infeasible"
            case.update(evidence=evidence, target_plan=request[0])
        elif identity not in cpu_results:
            outcome = "missing_cpu_reference"
        else:
            target, gucs = request
            sql = requested_sql(env, splits, source_record)
            planned = preflight_placement(env, query["bench"], sql, gucs, target)
            case["preflight"] = planned
            outcome = "planning_failed"
            if planned["status"] in {"matched", "deferred"}:
                record, = run_case(env=env, env_fixed=metadata, splits=splits, bench=query["bench"],
                                   query_id=query["id"], sql=sql, mode="native", reps=1,
                                   gucs=gucs, target_plan=target)
                result_correct = record["result"] == cpu_results[identity]
                if record["result"] is not None:
                    counts["result_checked"] += 1
                    counts["result_mismatch"] += int(not result_correct)
                case.update(run_id=record["run_id"], result_matches_cpu=result_correct,
                            mismatches=record["constraints"]["mismatches"], error=record["error"],
                            fallback=record["fallback"], workers_launched=record["actual"]["summary"].get("workers_launched"))
                outcome = "verified" if record_succeeded(record) and result_correct else "execution_failed"
        verdict = classify_placement(planned, record, result_correct, statement_timeout_s,
                                     excluded=outcome == "proven_infeasible")
        case.update(verdict)
        case["outcome"] = outcome
        if record is not None:
            append_jsonl(out / "records.jsonl", {**record, **verdict})
        if outcome == "proven_infeasible":
            append_jsonl(out / "exclusions.jsonl", case)
        append_jsonl(out / "cases.jsonl", case)
        counts[outcome] += 1
        execution_statuses[verdict["exec_status"]] += 1
        if outcome not in {"not_applicable", "proven_infeasible"}:
            plan_matches[verdict["plan_match"]] += 1
        per_query.setdefault(f"{query['bench']}:{query['id']}", Counter())[outcome] += 1
        if len(records) <= 20 or index == 1 or index % 10 == 0:
            print(f"{index}/{len(records)} {query['bench']}:{query['id']} {arm} {outcome}", flush=True)
    denominator = len(records) - counts["not_applicable"] - counts["proven_infeasible"]
    rate = counts["verified"] / denominator if denominator else None
    threshold = {1: 1.0, 2: 0.95, 3: 0.90, 4: 0.80}[level]
    passed = rate is not None and rate >= threshold and counts["result_mismatch"] == 0
    write_json(out / "summary.json", {
        "schema": "ggqo.stage5.strict-replay.v1", "level": level, "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "cpu_source": str(cpu_source),
        "databases": {name: env.databases[name] for name in sorted({row["query"]["bench"] for row in records})},
        "statement_timeout_s": statement_timeout_s, "attempted": len(records), "feasible_denominator": denominator,
        "verified": counts["verified"], "pass_rate": rate, "threshold": threshold, "passed": passed,
        "plan_match": {"matched": plan_matches[True], "mismatched": plan_matches[False],
                       "unknown": plan_matches[None],
                       "rate": plan_matches[True] / denominator if denominator else None},
        "execution_statuses": dict(execution_statuses),
        "outcomes": dict(counts), "per_query": {key: dict(value) for key, value in per_query.items()},
    })
    return passed
