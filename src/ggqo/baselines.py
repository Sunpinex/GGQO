"""清点基线覆盖范围，在本机调参并预演开发集和验证集。"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from random import Random
from statistics import geometric_mean, median

import yaml

from .config import guc_prelude, load_env, load_env_fixed
from .db import explain_json, run_psql
from .plan import device, logical_plan, partition_scan_aliases, placement_mismatches, summarize, walk
from .record import append_jsonl
from .runner import execution_gucs, record_succeeded, run_case
from .splits import load_splits, split_of

_NOT_READY = ("database system is in recovery mode", "database system is starting up", "connection refused")
_CONNECTION_LOST = (*_NOT_READY, "connection to server was lost", "server closed the connection unexpectedly",
                    "terminating connection due to crash of another server process")
_PLACEMENT_REJECTED = "query plan cannot satisfy pg_strom.device_map assignment:"


def mentions_database_error(record: dict, messages: tuple[str, ...]) -> bool:
    return any(message in (record.get("error") or "").lower() for message in messages)


def wait_for_database(env, native_gucs: dict, sql: str) -> bool:
    prelude = guc_prelude({**native_gucs, "pg_strom.enabled": "on"}, 3)
    statements = prelude + ["SELECT NOT pg_is_in_recovery()", f"EXPLAIN (FORMAT JSON) {sql}"]
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        result = run_psql(env, env.databases["tpch"], statements, timeout_s=4)
        if result.rc == 0:
            state, plan = result.out.split("\n", 1)
            if state == "t" and any(device(node) == "gpu" for _, node in walk(json.loads(plan)[0]["Plan"])):
                return True
        time.sleep(1)
    return False


def write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def load_protocol(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    protocol = yaml.safe_load(raw)
    for key in ("seed", "statement_timeout_s", "repetitions"):
        if type(protocol[key]) is not int or protocol[key] < 1:
            raise ValueError(f"{key} 须为正整数")
    profiles = protocol["profiles"]
    if protocol["reference_profile"] not in profiles:
        raise ValueError("原生调参的参考档须在候选配置中")
    for settings in [protocol["common"], *profiles.values()]:
        if not all(isinstance(key, str) and isinstance(value, str) for key, value in settings.items()):
            raise ValueError("会话设置的名称和值须为字符串")
    return protocol, hashlib.sha256(raw).hexdigest()


def tune(env, splits: dict, protocol: dict, checksum: str, out: Path) -> bool:
    from .baseline_coverage import query_file

    queries = {}
    for bench, ids in protocol["tuning_queries"].items():
        for query_id in map(str, ids):
            if split_of(splits, bench, query_id) != "dev":
                raise ValueError(f"原生调参仅使用开发集。{bench} {query_id} 的划分有误")
            case = bench, query_id
            if case in queries:
                raise ValueError(f"重复调参查询 {bench} {query_id}")
            file = query_file(Path(env.repo_root), *case)
            queries[case] = file.read_text(encoding="utf-8")
    if not queries:
        raise ValueError("调参须选择开发查询")
    metadata = load_env_fixed(env.env_fixed_path)
    env = replace(env, statement_timeout_s=protocol["statement_timeout_s"])
    profiles = protocol["profiles"]
    reference_profile = protocol["reference_profile"]
    reps = protocol["repetitions"]
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "protocol.json", {
        "protocol": protocol,
        "protocol_sha256": checksum,
        "split_sha256": splits["sha256"],
        "cpu_reference_records": len(queries),
        "planned_native_records": len(queries) * len(profiles) * reps,
        "query_suite": [{"bench": b, "query_id": q} for b, q in queries],
    })
    cases = {}
    for (bench, query_id), sql in queries.items():
        case_name = f"{bench}:{query_id}"
        options = dict(env_fixed=metadata, splits=splits, bench=bench, query_id=query_id, sql=sql, reps=1)
        (reference,) = run_case(env=replace(env, warmup=True), mode="cpu", gucs=protocol["common"], **options)
        reference["baseline"] = {"role": "cpu_reference"}
        append_jsonl(out / "records.jsonl", reference)
        reference_ok = record_succeeded(reference) and reference["result"] is not None
        times = {name: [] for name in profiles}
        outcomes = {name: [] for name in profiles}
        rng = Random(f"{protocol['seed']}:{case_name}")
        for rep in range(1, reps + 1):
            order = list(profiles)
            rng.shuffle(order)
            for position, name in enumerate(order, 1):
                (record,) = run_case(
                    env=replace(env, warmup=rep == 1), mode="native",
                    gucs={**protocol["common"], **profiles[name]}, **options,
                )
                timing = record["timing"]
                components = (timing["planning_ms"], timing["execution_ms"])
                outcome = "ok"
                if not reference_ok:
                    outcome = "missing_cpu_reference"
                elif not record_succeeded(record):
                    outcome = "execution_or_plan_failed"
                elif record["result"] != reference["result"]:
                    outcome = "result_mismatch"
                elif None in components or not all(math.isfinite(ms) and ms >= 0 for ms in components):
                    outcome = "missing_time"
                elif sum(components) <= 0:
                    outcome = "missing_time"
                if outcome == "ok":
                    times[name].append(sum(components))
                outcomes[name].append(outcome)
                record["rep"] = rep
                record["baseline"] = {"profile": name, "position": position, "outcome": outcome}
                append_jsonl(out / "records.jsonl", record)
        cases[case_name] = {
            "sql_sha256": reference["query"]["sql_sha256"],
            "cpu_reference": reference["result"] if reference_ok else None,
            "profiles": {
                name: {"outcomes": outcomes[name], "median_ms": median(values) if len(values) == reps else None}
                for name, values in times.items()
            },
        }
        print(f"{case_name} 完成 {sum(map(len, times.values()))}/{len(profiles) * reps} 次有效测量", flush=True)

    scores = {}
    for name in profiles:
        pairs = [(row["profiles"][name]["median_ms"], row["profiles"][reference_profile]["median_ms"])
                 for row in cases.values()]
        if all(value is not None and ref is not None for value, ref in pairs):
            scores[name] = geometric_mean(value / ref for value, ref in pairs)
    selected = min(scores, key=scores.get, default=None)
    write_json(out / "summary.json", {
        "schema": "ggqo.stage5.native-tuning.v1",
        "protocol_sha256": checksum, "split_sha256": splits["sha256"],
        "time_metric": "PostgreSQL Planning Time + Execution Time",
        "relative_geomeans": scores, "selected_profile": selected,
        "selected_gucs": {**protocol["common"], **profiles[selected]} if selected else None,
        "cases": cases,
    })
    return selected is not None


def preflight_placement(env, bench: str, sql: str, gucs: dict, target: dict, *,
                        cpu_structure: tuple | None = None) -> dict:
    from .baseline_placement import structure_signature

    settings = execution_gucs("native", gucs, target)
    result = {"target_plan": target, "gucs": settings, "error": None, "mismatches": []}
    try:
        document, response = explain_json(
            env, env.databases[bench], sql,
            guc_prelude(settings, env.statement_timeout_s), analyze=False,
        )
        root = document["Plan"]
        actual = logical_plan(root, partition_scan_aliases(response.err))
        summary = summarize(root, actual)
    except (IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        message = str(error)
        if _PLACEMENT_REJECTED in message:
            return {**result, "status": "planning_error", "error": message}
        return {**result, "status": "deferred", "error": message, "reason": "未取得可判定的规划输出"}

    result.update(plan_sha256=summary["plan_sha256"], workers_planned=summary["workers_planned"])
    visible_scans = {
        (tuple(op["scope"]), (op["partition_parent_alias"],) if "partition_parent_alias" in op
         else tuple(op["aliases"]))
        for op in actual["operators"] if op["kind"] == "scan"
    }
    # The current host emits partition parent aliases only under EXPLAIN ANALYZE.
    if actual["unmapped"] or any(
        op["kind"] == "scan" and (tuple(op["scope"]), tuple(op["aliases"])) not in visible_scans
        for op in target["operators"]
    ):
        return {**result, "status": "deferred", "reason": "规划输出缺少算子或分区父别名映射"}

    mismatches = placement_mismatches(target, actual, summary, planned=True)
    if cpu_structure is not None and structure_signature(actual) != cpu_structure:
        mismatches.append("规划结构与纯 CPU 参考不一致")
    return {**result, "status": "rejected" if mismatches else "matched", "mismatches": mismatches}


def summarize_rehearsal(cases: list[dict]) -> dict:
    counts = Counter(case["outcome"] for case in cases)
    targets = [case for case in cases if case["target_eligible"]]
    strict = Counter()
    preflight = Counter()
    proposed = sum(case.get("proposed_placements", 0) for case in targets)
    for case in targets:
        for name, arm in case["arms"].items():
            if name.startswith("cpu-tree-") or name in {"fixed", "max-gpu-request"}:
                strict[arm["outcome"]] += 1
        preflight.update(case.get("placement_preflight", {}).values())
    return {
        "native_cpu_pairs": {status: counts[status] for status in ("ok", "baseline_failed", "static_exclusion")},
        "target_eligible": len(targets),
        "strict_requests": {"attempted": strict.total(), "verified": strict["ok"],
                            "outcomes": dict(strict)},
        "placement_preflight": {
            "proposed": proposed, "checked": preflight.total(),
            "unchecked": proposed - preflight.total(),
            "executed": strict.total(), "verified": strict["ok"], "outcomes": dict(preflight),
            "records_path": "placement-preflight.jsonl" if preflight else None,
        },
        "cpu_tree_gpu_verified_queries": sum(case.get("ordered_gpu_placements_verified", 0) > 0
                                             for case in targets),
        "strong_decoupled_cpu_selections": sum(case.get("selections", {}).get("strong_decoupled") == "cpu"
                                               for case in targets),
        "cpu_recoveries": sum(bool(case.get("recovery")) for case in cases),
        "verified_cpu_recoveries": sum(bool((case.get("recovery") or {}).get("result_verified"))
                                       for case in cases),
    }


def rehearse(env, splits: dict, protocol: dict, checksum: str, selection: Path,
             out: Path, bench_filter: str | None, retry_from: Path | None = None) -> bool:
    from .baseline_coverage import inventory, query_file
    from .baseline_placement import PLACEMENT_MENU_VERSION, placement_arms, structure_signature

    tuned = json.loads(selection.read_text(encoding="utf-8"))
    name = tuned["selected_profile"]
    if (tuned["protocol_sha256"] != checksum or tuned["split_sha256"] != splits["sha256"]
            or name not in protocol["profiles"]):
        raise ValueError("调参选择与现有协议或数据划分不一致")
    if tuned["selected_gucs"] != {**protocol["common"], **protocol["profiles"][name]}:
        raise ValueError("全局调参配置与冻结协议不一致")

    repo_root = Path(env.repo_root)
    static = inventory(repo_root, splits)
    sql_hashes = tuned.get("tuning_sql_sha256")
    if sql_hashes is None:
        sql_hashes = {key: case["sql_sha256"] for key, case in tuned["cases"].items()}
    expected = {f"{bench}:{query_id}" for bench, ids in protocol["tuning_queries"].items() for query_id in ids}
    if sql_hashes.keys() != expected:
        raise ValueError("冻结配置缺少完整的开发查询摘要")
    for entry in static["entries"]:
        key = f"{entry['bench']}:{entry['query_id']}"
        if key in sql_hashes:
            content = (repo_root / entry["sql_file"]).read_text(encoding="utf-8")
            if hashlib.sha256(content.encode("utf-8")).hexdigest() != sql_hashes[key]:
                raise ValueError(f"调参后 SQL 内容已变化。{entry['sql_file']}")
    entries = [row for row in static["entries"] if row["split"] in {"dev", "val"}
               and (bench_filter is None or row["bench"] == bench_filter)]
    entries.sort(key=lambda row: (row["split"] == "val", row["bench"], int(row["query_id"])))
    metadata = load_env_fixed(env.env_fixed_path)
    env = replace(env, warmup=False, statement_timeout_s=protocol["statement_timeout_s"])
    shared = {"default_transaction_read_only": "on", "pg_strom.enable_gpucache": "off"}
    cpu_gucs = {**protocol["common"], **shared}
    native_gucs = {**tuned["selected_gucs"], **shared}
    readiness_sql = query_file(repo_root, "tpch", "6").read_text(encoding="utf-8")
    required_roles = ("cpu", "native-tuned")
    check_placements = True
    if retry_from is not None:
        previous = json.loads((retry_from / "protocol.json").read_text(encoding="utf-8"))
        if previous.get("placement_menu_version", 1) != PLACEMENT_MENU_VERSION:
            raise ValueError("恢复重跑须复用原预演的设备指派菜单版本")
        check_placements = previous.get("placement_preflight", False)
        if (previous["protocol_sha256"] != checksum or previous["split_sha256"] != splits["sha256"]
                or previous["selected_gucs"] != native_gucs):
            raise ValueError("恢复重跑须复用原预演的协议、划分和原生配置")
        old_entries = {(row["bench"], row["query_id"]): row for row in previous["entries"]}
        pending = set()
        with (retry_from / "cases.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                case = json.loads(line)
                if (case.get("placement_preflight_interrupted") or
                        all(mentions_database_error(case["arms"].get(arm, {}), _NOT_READY)
                            for arm in required_roles)):
                    pending.add((case["bench"], case["query_id"]))
        entries = [row for row in entries if (row["bench"], row["query_id"]) in pending]
        if any(row != old_entries[(row["bench"], row["query_id"])] for row in entries):
            raise ValueError("恢复重跑的静态清单或 SQL 已变化")
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "protocol.json", {
        "protocol_sha256": checksum, "split_sha256": splits["sha256"],
        "parser_version": static["parser_version"], "scope": bench_filter or "all",
        "selected_gucs": native_gucs, "selected_profile": name,
        "placement_menu_version": PLACEMENT_MENU_VERSION,
        "placement_preflight": check_placements,
        "selection_sha256": hashlib.sha256(selection.read_bytes()).hexdigest(),
        "timed_repetitions": 1, "warmup": False, "recovery_limit_per_query": 1,
        "retry_from": str(retry_from) if retry_from is not None else None,
        "entries": entries,
    })
    if not wait_for_database(env, native_gucs, readiness_sql):
        raise RuntimeError("数据库或 GPU 服务仍未就绪，预演未执行")

    def measure(entry: dict, sql: str) -> dict:
        runs: dict[str, dict] = {}
        reference = None
        host_interrupted = False
        preflight_interrupted = False

        def execute(arm: str, mode: str, gucs: dict, target: dict | None = None) -> dict:
            nonlocal host_interrupted
            (record,) = run_case(
                env=env, env_fixed=metadata, splits=splits,
                bench=entry["bench"], query_id=entry["query_id"], sql=sql, mode=mode,
                reps=1, gucs=gucs, target_plan=target,
            )
            planning = record["timing"]["planning_ms"]
            execution = record["timing"]["execution_ms"]
            actual = record["actual"]["logical_plan"]
            outcome = "ok"
            if not record_succeeded(record):
                outcome = "execution_or_plan_failed"
            elif record["result"] is None or (arm != "cpu" and reference is None):
                outcome = "missing_cpu_reference"
            elif arm != "cpu" and record["result"] != reference:
                outcome = "result_mismatch"
            elif arm.startswith("cpu-tree-") and structure_signature(actual) != cpu_structure:
                outcome = "structure_mismatch"
            elif planning is None or execution is None or not math.isfinite(planning + execution):
                outcome = "missing_time"
            gpu_ops = sum(op["device"] == "gpu" and (op["actual_loops"] or 0) > 0
                          for op in (actual or {}).get("operators", ()))
            record["baseline"] = {"arm": arm, "outcome": outcome, "gpu_operators": gpu_ops}
            append_jsonl(out / "records.jsonl", record)
            runs[arm] = record
            if mentions_database_error(record, _CONNECTION_LOST):
                host_interrupted = True
                if not wait_for_database(env, native_gucs, readiness_sql):
                    raise RuntimeError("数据库或 GPU 服务未恢复，已保留本轮执行记录")
            return record

        cpu = execute("cpu", "cpu", cpu_gucs)
        reference = cpu["result"] if cpu["baseline"]["outcome"] == "ok" else None
        cpu_structure = structure_signature(cpu["actual"]["logical_plan"])
        native = execute("native-tuned", "native", native_gucs) if not host_interrupted else None
        arms = (placement_arms(entry, cpu, native)
                if entry["target_eligible"] and reference is not None and not host_interrupted else {})
        preflight_statuses = {}
        for arm, (target, spec) in arms.items():
            # The parser only admits unquoted SQL aliases with identifier characters.
            gucs = {**native_gucs, "pg_strom.device_map": f"'{spec}'"}
            if "workers" in target:
                gucs.pop("max_parallel_workers_per_gather", None)
            if arm == "fixed":
                gucs.update({"pg_strom.enable_gpujoin": "off", "pg_strom.enable_gpupreagg": "off"})
            if check_placements:
                check = preflight_placement(
                    env, entry["bench"], sql, gucs, target,
                    cpu_structure=cpu_structure if arm.startswith("cpu-tree-") else None,
                )
                preflight_statuses[arm] = check["status"]
                append_jsonl(out / "placement-preflight.jsonl", {
                    "bench": entry["bench"], "query_id": entry["query_id"],
                    "sql_sha256": entry["sql_sha256"], "arm": arm, **check,
                })
                if mentions_database_error(check, _CONNECTION_LOST):
                    host_interrupted = True
                    preflight_interrupted = True
                    if not wait_for_database(env, native_gucs, readiness_sql):
                        raise RuntimeError("数据库或 GPU 服务未恢复，已保留规划预检记录")
                    break
                if check["status"] in {"planning_error", "rejected"}:
                    continue
            execute(arm, "native", gucs, target)
            if host_interrupted:
                break

        def valid(arm: str) -> bool:
            return arm in runs and runs[arm]["baseline"]["outcome"] == "ok"

        def elapsed(arm: str) -> float:
            timing = runs[arm]["timing"]
            return timing["planning_ms"] + timing["execution_ms"]

        strong_candidates = [arm for arm in runs if valid(arm)
                             and (arm == "cpu" or arm.startswith("cpu-tree-"))]
        strong = min(strong_candidates, key=elapsed, default=None) if arms else None
        gpu_candidates = [arm for arm in runs if valid(arm) and runs[arm]["baseline"]["gpu_operators"] > 0]
        max_gpu = max(gpu_candidates, key=lambda arm: runs[arm]["baseline"]["gpu_operators"],
                      default=None) if arms else None
        recovery = None
        if reference is not None and (not valid("native-tuned") or (arms and max_gpu is None)):
            execute("cpu-recovery", "cpu", cpu_gucs)
            recovery = {"arm": "cpu-recovery", "result_verified": valid("cpu-recovery")}
        return {
            "bench": entry["bench"], "query_id": entry["query_id"], "split": entry["split"],
            "target_eligible": entry["target_eligible"], "target_reason": entry["target_reason"],
            "host_interrupted": host_interrupted,
            "placement_preflight_interrupted": preflight_interrupted,
            "proposed_placements": len(arms),
            "placement_preflight": preflight_statuses,
            "ordered_gpu_placements_verified": sum(
                arm.startswith("cpu-tree-") and valid(arm) and runs[arm]["baseline"]["gpu_operators"] > 0
                for arm in runs
            ),
            "outcome": "ok" if all(valid(arm) for arm in required_roles) else "baseline_failed",
            "selections": {
                "strong_decoupled": strong, "maximum_gpu_in_menu": max_gpu,
                "input_residency": "cpu" if reference is not None else None,
            },
            "recovery": recovery,
            "arms": {arm: {**record["baseline"], "run_id": record["run_id"],
                           "error": record["error"], "result": record["result"],
                           "status": record["status"], "constraints": record["constraints"],
                           "fallback": record["fallback"]}
                     for arm, record in runs.items()},
        }

    cases = []
    for entry in entries:
        if entry["read_only"]:
            data = (repo_root / entry["sql_file"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != entry["sql_sha256"]:
                raise ValueError(f"清点后 SQL 内容已变化。{entry['sql_file']}")
            case = measure(entry, data.decode("utf-8"))
        else:
            case = {**entry, "outcome": "static_exclusion", "arms": {}}
        cases.append(case)
        append_jsonl(out / "cases.jsonl", case)
        print(f"{entry['split']} {entry['bench']} {entry['query_id']} {case['outcome']}", flush=True)
    metrics = summarize_rehearsal(cases)
    write_json(out / "summary.json", {
        "schema": "ggqo.stage5.baseline-rehearsal.v1", "selected_profile": name,
        "placement_menu_version": PLACEMENT_MENU_VERSION,
        "scope": bench_filter or "all", "expected_queries": len(entries),
        "records": sum(len(case["arms"]) for case in cases),
        **metrics,
        "cases_path": "cases.jsonl", "records_path": "records.jsonl",
    })
    return metrics["native_cpu_pairs"]["baseline_failed"] == 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inventory", "tune", "rehearse", "audit", "strict-replay", "acceptance"))
    parser.add_argument("--config", default=Path("configs/local.yaml"), type=Path)
    parser.add_argument("--protocol", default=Path("configs/stage5_baselines.yaml"), type=Path)
    parser.add_argument("--out", type=Path, required=True, help="写入新输出目录")
    parser.add_argument("--selection", type=Path, help="调参生成的 summary.json")
    parser.add_argument("--bench", choices=("tpch", "tpcds", "job"), help="只预演指定基准")
    parser.add_argument("--retry-from", type=Path, help="重跑此前因数据库尚在恢复而未执行的查询")
    parser.add_argument("--frozen-records", type=Path, help="待复验的原始指派 JSONL")
    parser.add_argument("--query", action="append", default=[], help="只检查指定查询，格式为 基准:编号[/方案]")
    parser.add_argument("--arm", action="append", default=[], help="只检查指定方案，可重复给出")
    parser.add_argument("--cpu-records", type=Path, help="冻结的纯 CPU 参考所在的 JSONL")
    parser.add_argument("--audit-from", type=Path, help="与冻结分母对应的候选诊断目录")
    parser.add_argument("--replay-from", type=Path, help="验收账本的原始复核目录")
    parser.add_argument("--overlay", type=Path, action="append", default=[], help="按顺序纳入定点复验目录")
    parser.add_argument("--storage-evidence", type=Path, help="文本无法内联的临时表和计划证据目录")
    parser.add_argument("--level", type=int, choices=(1, 2, 3, 4), default=4, help="逐维放开的级别")
    args = parser.parse_args(argv)
    try:
        if args.action == "acceptance":
            from .placement_acceptance import write_acceptance

            if args.frozen_records is None or args.replay_from is None:
                parser.error("验收汇总需要 --frozen-records 和 --replay-from")
            write_acceptance(args.frozen_records, args.replay_from, args.out, args.overlay,
                             storage_evidence=args.storage_evidence)
            return 0
        env = load_env(args.config)
        splits = load_splits(args.config.resolve().with_name("splits.json"))
        if args.action == "inventory":
            from .baseline_coverage import inventory

            report = inventory(Path(env.repo_root), splits)
            args.out.mkdir(parents=True, exist_ok=False)
            write_json(args.out / "inventory.json", report)
            return 0
        if args.action == "audit":
            from .placement_audit import audit

            if args.frozen_records is None:
                parser.error("规划诊断需要 --frozen-records")
            return int(not audit(env, splits, args.frozen_records, args.out, args.bench, args.query, args.arm))
        protocol, checksum = load_protocol(args.protocol)
        if args.action == "strict-replay":
            from .placement_audit import strict_replay

            if args.frozen_records is None or args.cpu_records is None:
                parser.error("严格复验需要 --frozen-records 和 --cpu-records")
            return int(not strict_replay(env, splits, args.frozen_records, args.cpu_records,
                                         args.out, args.bench, args.query, args.arm, args.level,
                                         args.audit_from, protocol["statement_timeout_s"]))
        if args.action == "rehearse":
            if args.selection is None:
                parser.error("基线预演需要 --selection")
            return int(not rehearse(env, splits, protocol, checksum, args.selection, args.out, args.bench,
                                    args.retry_from))
        return int(not tune(env, splits, protocol, checksum, args.out))
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
