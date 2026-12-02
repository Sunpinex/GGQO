"""根据静态查询形状和已观测计划生成基线设备指派。"""
from __future__ import annotations

from .plan import target_device_map


PLACEMENT_MENU_VERSION = 2

_FACT_TABLES = {
    "tpch": {"lineitem"},
    "tpcds": {"store_sales", "catalog_sales", "web_sales"},
    "job": {"cast_info", "movie_info", "movie_info_idx", "movie_keyword"},
}


def structure_signature(logical_plan: dict | None) -> tuple:
    """保留逻辑结构、连接方向和算法，忽略设备及物理融合形式。"""
    signature = []
    for operator in (logical_plan or {}).get("operators") or []:
        kind = operator["kind"]
        if kind == "aggregate_final":
            continue
        signature.append((
            kind,
            tuple(operator.get("scope") or ()),
            tuple(sorted(operator.get("aliases") or ())),
            tuple(tuple(sorted(side)) for side in operator.get("input_aliases") or ()),
            (operator.get("join_type") or "") if kind == "join" else "",
            (operator.get("algorithm") or "") if kind == "join" else "",
        ))
    return tuple(sorted(signature))


def _mappable_tree(record: dict | None, aliases: list[str]) -> tuple[list[dict], int] | None:
    actual = (record or {}).get("actual") or {}
    logical = actual.get("logical_plan") or {}
    workers = (actual.get("summary") or {}).get("workers_launched")
    if logical.get("unmapped") or type(workers) is not int or workers < 0:
        return None
    operators = [
        operator for operator in logical.get("operators") or []
        if operator["kind"] != "aggregate_final"
    ]
    if any(operator.get("scope") or operator["kind"] not in {"scan", "join", "preagg"}
           for operator in operators):
        return None
    scans = [operator for operator in operators if operator["kind"] == "scan"]
    if sorted(tuple(scan.get("aliases") or ()) for scan in scans) != sorted((a,) for a in aliases):
        return None

    preaggs = [operator for operator in operators if operator["kind"] == "preagg"]
    all_aliases = tuple(sorted(aliases))
    if len(preaggs) > 1 or any(tuple(sorted(op["aliases"])) != all_aliases for op in preaggs):
        return None
    remaining = {(alias,) for alias in aliases}
    for op in operators:
        if op["kind"] != "join":
            continue
        sides = [tuple(sorted(side)) for side in op.get("input_aliases") or []]
        joined = tuple(sorted(op["aliases"]))
        if (op.get("join_type") != "Inner" or len(sides) != 2 or sides[0] == sides[1]
                or any(side not in remaining for side in sides)
                or tuple(sorted(sides[0] + sides[1])) != joined):
            return None
        remaining.difference_update(sides)
        remaining.add(joined)
    if remaining != {all_aliases}:
        return None
    return operators, workers


def _tree_targets(
    operators: list[dict], *, gpu_hash: bool, gpu_preagg: bool, keep_native_gpu: bool = False,
) -> list[dict]:
    nested_loop_inner = {
        alias
        for operator in operators
        if operator["kind"] == "join" and operator.get("algorithm") == "nestloop"
        for alias in operator["input_aliases"][1]
    }
    indexed_scan_types = {"Index Scan", "Index Only Scan", "Bitmap Heap Scan"}
    input_devices = {}
    targets = []
    for operator in operators:
        kind = operator["kind"]
        aliases = operator["aliases"]
        input_key = tuple(sorted(aliases))
        target = {"kind": kind, "aliases": aliases, "device": "gpu"}
        if kind == "scan" and (
            aliases[0] in nested_loop_inner and operator.get("algorithm") in indexed_scan_types
        ):
            target["device"] = "cpu"
        if kind == "join":
            algorithm = operator.get("algorithm")
            if not ((gpu_hash and algorithm == "hash") or
                    (keep_native_gpu and operator["device"] == "gpu")):
                target["device"] = "cpu"
            target["input_aliases"] = operator["input_aliases"]
            if algorithm is not None:
                target["algorithm"] = algorithm
            if algorithm == "hash":
                target["build_aliases"] = operator["input_aliases"][1]
        if kind == "preagg":
            if not gpu_preagg or input_devices.get(input_key) != "gpu":
                target["device"] = "cpu"
        else:
            input_devices[input_key] = target["device"]
        targets.append(target)
    return targets


def placement_arms(
    entry: dict, cpu_record: dict | None, native_record: dict | None,
) -> dict[str, tuple[dict, str]]:
    """生成本机可请求的目标。实际设备、结构和结果由运行记录核验。"""
    aliases = entry.get("aliases") or []
    relations = entry.get("relations") or []
    if (not entry.get("target_eligible", True) or not aliases or len(aliases) != len(relations)
            or len(set(aliases)) != len(aliases)):
        return {}
    arms: dict[str, tuple[dict, str]] = {}

    def add(name: str, operators: list[dict], workers: int | None = None) -> None:
        target = {"schema": "ggqo.plan.v1", "operators": operators}
        if workers is not None:
            target["workers"] = workers
        try:
            spec, normalized = target_device_map(target)
        except ValueError:
            return
        if name.startswith("cpu-tree-") and any(
            normalized == previous for label, (previous, _) in arms.items()
            if label.startswith("cpu-tree-")
        ):
            return
        arms[name] = (normalized, spec)

    cpu_tree = _mappable_tree(cpu_record, aliases)
    if cpu_tree is not None:
        operators, workers = cpu_tree
        for name, gpu_hash, gpu_preagg in (
            ("cpu-tree-scans", False, False),
            ("cpu-tree-hash", True, False),
            ("cpu-tree-preagg", True, True),
        ):
            add(name, _tree_targets(operators, gpu_hash=gpu_hash, gpu_preagg=gpu_preagg), workers)

    max_gpu_tree = _mappable_tree(native_record, aliases) or cpu_tree
    if max_gpu_tree is not None:
        operators, workers = max_gpu_tree
        add("max-gpu-request", _tree_targets(
            operators, gpu_hash=True, gpu_preagg=True, keep_native_gpu=True
        ), workers)

    fact_tables = _FACT_TABLES.get(entry.get("bench"), set())
    add("fixed", [
        {"kind": "scan", "aliases": [alias], "device": "gpu" if relation in fact_tables else "cpu"}
        for alias, relation in zip(aliases, relations)
    ])
    return arms
