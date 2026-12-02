"""计划描述：节点身份、结构摘要、计划指纹。"""
from __future__ import annotations

import hashlib
import json
import re


def placement_target(spec: str) -> dict:
    """将宿主的设备指令保存为结构化目标。"""
    operators = []
    seen = set()
    for item in spec.split(";"):
        operator, colon, assignment = item.strip().partition(":")
        names, equals, target = assignment.partition("=")
        operator, target = operator.strip(), target.strip()
        sides = [[name.strip() for name in side.split(",")] for side in names.split("+")]
        aliases = sorted(name for side in sides for name in side)
        if (
            not colon or not equals or target not in {"cpu", "gpu", "any"}
            or operator not in {"scan", "join", "preagg"}
            or (target == "any" and (operator != "join" or len(sides) != 2))
            or not all(aliases) or len(aliases) != len(set(aliases))
            or any(any(char in name for char in ":=") for name in aliases)
            or len(sides) > (2 if operator == "join" else 1)
            or (operator == "scan" and len(aliases) != 1)
            or (operator == "join" and len(aliases) < 2)
        ):
            raise ValueError(f"无效的算子设备指令：{item}")
        identity = operator, tuple(aliases)
        if identity in seen:
            raise ValueError(f"重复的算子设备指令：{item}")
        seen.add(identity)
        entry = {"kind": operator, "aliases": aliases, "device": target, "scope": []}
        if len(sides) == 2:
            entry["input_aliases"] = [sorted(side) for side in sides]
        operators.append(entry)
    return {"schema": "ggqo.plan.v1", "operators": operators}


def target_device_map(target: dict, *, exact_join_order: bool = False,
                      hard_prune: bool = False) -> tuple[str, dict]:
    """将可执行目标转换为宿主指令，并保留需要与实测核对的条件。"""
    if not isinstance(target, dict) or set(target) - {"schema", "operators", "workers"}:
        raise ValueError("目标计划只接受 schema、operators 和 workers")
    operators = target.get("operators")
    workers = target.get("workers")
    if target.get("schema") != "ggqo.plan.v1" or not isinstance(operators, list) or not operators:
        raise ValueError("目标计划须包含 ggqo.plan.v1 和非空 operators")
    if "workers" in target and (type(workers) is not int or workers < 0):
        raise ValueError("目标计划的 workers 须为非负整数")

    def names(value):
        if not isinstance(value, list) or not value or any(
            not isinstance(alias, str) or not alias or alias != alias.strip()
            or any(char in alias for char in ":,+=;") for alias in value
        ):
            raise ValueError("目标算子须提供有效的 SQL 别名列表")
        return sorted(value)

    assignments = []
    conditions = []
    for operator in operators:
        required = {"kind", "aliases", "device"}
        allowed = required | {"input_aliases", "algorithm", "build_aliases"}
        if not isinstance(operator, dict) or not required <= operator.keys() or operator.keys() - allowed:
            raise ValueError("目标算子须包含 kind、aliases、device，连接可附加输入、算法及构建侧")
        kind = operator["kind"]
        device_name = operator["device"]
        structure_only = hard_prune and kind == "join" and device_name == "any"
        if kind not in ("scan", "join", "preagg") or (
            device_name not in ("cpu", "gpu") and not structure_only
        ):
            raise ValueError("目标算子类型或设备无效")
        aliases = names(operator["aliases"])
        selector = ",".join(aliases)
        sides = operator.get("input_aliases")
        condition = {}
        if "input_aliases" in operator:
            if kind != "join" or not isinstance(sides, list) or len(sides) != 2:
                raise ValueError("连接的 input_aliases 须指定两组有序输入")
            sides = [names(side) for side in sides]
            if sorted(sides[0] + sides[1]) != aliases:
                raise ValueError("连接输入须分别覆盖声明的别名")
            selector = "+".join(",".join(side) for side in sides)
        if (exact_join_order or structure_only) and kind == "join" and sides is None:
            raise ValueError("限定连接搜索须提供每个连接的有序 input_aliases")
        if "algorithm" in operator:
            if kind != "join" or operator["algorithm"] not in ("hash", "merge", "nestloop", "gist"):
                raise ValueError("连接的 algorithm 无效")
            condition["algorithm"] = operator["algorithm"]
            if exact_join_order and device_name == "cpu" and condition["algorithm"] == "gist":
                raise ValueError("限定连接搜索的 CPU 算法须为 hash、merge 或 nestloop")
            if hard_prune and device_name == "gpu" and condition["algorithm"] not in {"hash", "nestloop"}:
                raise ValueError("阶段 5 的 GPU 连接目标须使用 hash 或 nestloop")
        if "build_aliases" in operator:
            build = names(operator["build_aliases"])
            if kind != "join" or condition.get("algorithm") != "hash" or (
                sides is not None and build != sides[1]
            ) or not set(build) < set(aliases):
                raise ValueError("构建侧须为哈希连接的内侧输入")
            condition["build_aliases"] = build
        assignments.append(f"{kind}:{selector}={device_name}")
        conditions.append(condition)
    device_map = ";".join(assignments)
    normalized = placement_target(device_map)
    for operator, condition in zip(normalized["operators"], conditions):
        operator.update(condition)
    if workers is not None:
        normalized["workers"] = workers
    if exact_join_order or hard_prune:
        device_map = ";".join(
            f"{assignment}/{op['algorithm']}" if (hard_prune or op["device"] == "cpu") and "algorithm" in op
            else assignment
            for assignment, op in zip(assignments, normalized["operators"])
        )
    return device_map, normalized


_GPU_JOIN = re.compile(r"GPU (?P<kind>.*Join) Quals \[(?P<depth>[1-9][0-9]*)\]")
_GPU_PROVIDERS = {"GpuScan", "GpuJoin", "GpuPreAgg"}
_CPU_JOIN = {"Hash Join": "hash", "Merge Join": "merge", "Nested Loop": "nestloop"}
_CPU_AGGREGATES = {"Aggregate", "Group", "Unique"}
_APPEND_NODES = {"Append", "Merge Append"}
_PARTITION_ALIAS_NOTICE = "NOTICE:  GGQO partition scan aliases: "


def partition_scan_aliases(stderr: str) -> dict[str, str]:
    """读取宿主为实际 EXPLAIN 别名提供的分区父表映射。"""
    for line in stderr.splitlines():
        if line.startswith(_PARTITION_ALIAS_NOTICE):
            aliases = json.loads(line[len(_PARTITION_ALIAS_NOTICE):])
            if not isinstance(aliases, dict) or any(
                not isinstance(parent, str) for parent in aliases.values()
            ):
                raise ValueError("宿主返回了无效的分区扫描别名映射")
            return aliases
    return {}


def logical_plan(root: dict, partition_aliases: dict[str, str] | None = None) -> dict:
    """将物理节点展开为有序的扫描、连接和聚合描述。"""
    operators: list[dict] = []
    unmapped: list[dict] = []
    partition_aliases = partition_aliases or {}

    def visit(node, physical_id, scope):
        node_type = node.get("Node Type")
        prov = provider(node)
        placement = device(node)
        inputs = []
        for index, child in enumerate(node.get("Plans") or []):
            path = f"{physical_id}.{index}"
            relationship = child.get("Parent Relationship")
            if relationship in {"InitPlan", "SubPlan"}:
                visit(child, path, [*scope, child.get("Subplan Name") or path])
            elif node_type == "Subquery Scan":
                visit(child, path, [*scope, node.get("Alias") or physical_id])
            else:
                inputs.extend(visit(child, path, scope))

        def emit(kind, children, *, alias=None, **details):
            aliases = [alias] if alias is not None else sorted({
                name for entry in children for name in entry["aliases"]
            })
            ids = [entry["id"] for entry in children]
            key = [scope, kind, aliases, ids, details.get("join_type")]
            encoded = json.dumps(key, ensure_ascii=False, separators=(",", ":"))
            entry = {
                "id": hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
                "kind": kind,
                "aliases": aliases,
                "scope": scope,
                "inputs": ids,
                "input_aliases": [entry["aliases"] for entry in children],
                "device": placement,
                "physical_id": physical_id,
                "physical_provider": prov,
                "actual_loops": node.get("Actual Loops"),
                "workers_planned": node.get("Workers Planned"),
                "workers_launched": node.get("Workers Launched"),
                "residency": {
                    "scan_engine": node.get("Scan-Engine"),
                    "pinned_inner": node.get("GPU Pinned Buffer"),
                },
                **details,
            }
            if kind == "scan" and alias in partition_aliases:
                entry["partition_parent_alias"] = partition_aliases[alias]
            operators.append(entry)
            return entry

        def emit_join(outer, inner, join_type, algorithm, predicate):
            sides = {
                "build": inner["id"], "probe": outer["id"], "build_aliases": inner["aliases"]
            } if algorithm == "hash" else {}
            return emit("join", [outer, inner], join_type=join_type, algorithm=algorithm,
                        predicate=predicate, **sides)

        relation = node.get("Relation Name")
        alias = node.get("Alias") or relation
        if prov in _GPU_PROVIDERS:
            cpu_outer = node.get("CPU Outer Input") is True
            steps = sorted(
                (int(match["depth"]), match["kind"], value)
                for key, value in node.items() if (match := _GPU_JOIN.fullmatch(key))
            )
            expected = len(inputs) - int(cpu_outer)
            if ((cpu_outer and not inputs) or (not cpu_outer and not relation)
                    or [depth for depth, _, _ in steps] != list(range(1, expected + 1))):
                unmapped.append({"physical_id": physical_id, "provider": prov,
                                 "reason": "missing_scan_or_join_inputs"})
                return []
            current = inputs.pop() if cpu_outer else emit(
                "scan", [], alias=alias, relation=relation, predicate=node.get("GPU Scan Quals"),
            )
            for (depth, kind, predicate), inner in zip(steps, inputs):
                algorithm = "nestloop"
                if f"GPU Inner Hash [{depth}]" in node:
                    algorithm = "hash"
                elif f"GPU GiST Join [{depth}]" in node:
                    algorithm = "gist"
                current = emit_join(current, inner, "Inner" if kind == "Join" else kind,
                                    algorithm, predicate)
            if prov == "GpuPreAgg":
                current = emit("preagg", [current], group_keys=node.get("GPU Group Key"))
            return [current]
        if node_type in _APPEND_NODES and inputs:
            return [emit("append", inputs, algorithm=node_type)]
        if relation and node_type not in {"Bitmap Index Scan"}:
            return [emit("scan", [], alias=alias, relation=relation,
                         predicate=node.get("Filter"), algorithm=node_type)]
        if node_type == "Subquery Scan" and alias:
            return [emit("scan", [], alias=alias, algorithm=node_type)]
        if node_type in _CPU_JOIN and len(inputs) == 2:
            predicate = next((node[key] for key in ("Hash Cond", "Merge Cond", "Join Filter")
                              if key in node), None)
            return [emit_join(*inputs, node.get("Join Type"), _CPU_JOIN[node_type], predicate)]
        if node_type in _CPU_AGGREGATES and len(inputs) == 1:
            kind = "aggregate_final" if (
                node.get("Partial Mode") == "Finalize"
                or inputs[0]["kind"] == "preagg"
            ) else "preagg"
            return [emit(kind, inputs, algorithm=node.get("Strategy"),
                         group_keys=node.get("Group Key"))]
        return inputs

    roots = visit(root, "0", [])
    units: dict[str, list[dict]] = {}
    for entry in operators:
        if entry["device"] == "gpu":
            units.setdefault(entry["physical_id"], []).append(entry)
    return {
        "schema": "ggqo.plan.v1",
        "roots": [entry["id"] for entry in roots],
        "operators": operators,
        "unmapped": unmapped,
        "fusion_groups": [
            {
                "physical_id": physical_id,
                "physical_provider": entries[0]["physical_provider"],
                "members": [entry["id"] for entry in entries],
                "fused": len(entries) > 1,
            }
            for physical_id, entries in units.items()
        ],
    }


def placement_mismatches(target: dict, observed: dict, summary: dict, *,
                         planned: bool = False) -> list[str]:
    mismatches = []
    for requested in target["operators"]:
        candidates = [
            entry for entry in observed["operators"]
            if all(entry.get(key) == requested[key] for key in ("kind", "scope"))
            and (entry["aliases"] if "partition_parent_alias" not in entry
                 else [entry["partition_parent_alias"]]) == requested["aliases"]
            and ("input_aliases" not in requested or entry["input_aliases"] == requested["input_aliases"])
        ]
        label = f"{requested['kind']}:{','.join(requested['aliases'])}"
        if len(candidates) != 1 and not (
            candidates and requested["kind"] == "scan"
            and all("partition_parent_alias" in entry for entry in candidates)
        ):
            mismatches.append(f"{label}：实际计划中有 {len(candidates)} 个匹配算子")
            continue
        for actual in candidates:
            node_label = f"{label} 的分区 {actual['aliases'][0]}" if "partition_parent_alias" in actual else label
            for field in ("device", "algorithm", "build_aliases"):
                if field in requested and requested[field] != "any" and actual.get(field) != requested[field]:
                    mismatches.append(f"{node_label} 的 {field}：请求 {requested[field]}，实际 {actual.get(field)}")
        if not planned and requested.get("device") != "any" and not any(
            (actual["actual_loops"] or 0) > 0 for actual in candidates
        ):
            mismatches.append(f"{label}：没有执行次数")
    workers = summary.get("workers_planned" if planned else "workers_launched")
    if "workers" in target and workers != target["workers"]:
        phase = "计划" if planned else "实际"
        mismatches.append(f"请求 {target['workers']} 个 workers，{phase} {workers}")
    return mismatches


def walk(node: dict, node_id: str = "0"):
    """按路径给每个节点稳定编号，并深度遍历。"""
    yield node_id, node
    for idx, child in enumerate(node.get("Plans", []) or []):
        yield from walk(child, f"{node_id}.{idx}")


def relset(node: dict) -> list[str]:
    rels = set()
    for _, cur in walk(node):
        name = cur.get("Relation Name")
        if name:
            rels.add(name)
    return sorted(rels)


def provider(node: dict) -> str | None:
    return node.get("Custom Plan Provider")


def device(node: dict) -> str:
    prov = provider(node)
    if prov and prov.startswith("Gpu"):
        return "gpu"
    return "cpu"


def is_join(node: dict) -> bool:
    ntype = node.get("Node Type", "")
    if "Join" in ntype or ntype == "Nested Loop":
        return True
    return provider(node) == "GpuPreAgg" and any(
        str(k).startswith("GPU Join Quals") for k in node
    )


def join_type(node: dict) -> str | None:
    if not is_join(node):
        return None
    return node.get("Join Type") or "Inner"


def structural(node: dict) -> dict:
    children = [structural(c) for c in node.get("Plans", []) or []]
    return {
        "type": node.get("Node Type"),
        "provider": provider(node),
        "relation": node.get("Relation Name"),
        "alias": node.get("Alias"),
        "join_type": join_type(node),
        "strategy": node.get("Strategy"),
        "children": children,
    }


def subtree_hash(node: dict) -> str:
    payload = json.dumps(structural(node), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def plan_hash(root: dict) -> str:
    return subtree_hash(root)


def _workers(node: dict) -> tuple[int, int]:
    planned = int(node.get("Workers Planned", 0) or 0)
    launched = int(node.get("Workers Launched", 0) or 0)
    workers = node.get("Workers") or []
    if workers:
        launched = max(launched, len(workers))
    return planned, launched


def summarize(root: dict, observed: dict | None = None) -> dict:
    nodes = list(walk(root))
    if observed is None:
        observed = logical_plan(root)
    gpu_providers: dict[str, int] = {}
    relations: set[str] = set()
    workers_planned = 0
    workers_launched = 0
    build_sides = []

    for node_id, node in nodes:
        prov = provider(node)
        if prov:
            gpu_providers[prov] = gpu_providers.get(prov, 0) + 1
        name = node.get("Relation Name")
        if name:
            relations.add(name)
        planned, launched = _workers(node)
        workers_planned = max(workers_planned, planned)
        workers_launched = max(workers_launched, launched)
        if node.get("Node Type") == "Hash Join":
            children = node.get("Plans", []) or []
            build_child = None
            probe_child = None
            for idx, child in enumerate(children):
                if child.get("Node Type") == "Hash":
                    build_child = f"{node_id}.{idx}"
                else:
                    probe_child = f"{node_id}.{idx}"
            build_sides.append(
                {"node_id": node_id, "build_child": build_child, "probe_child": probe_child}
            )
        elif prov == "GpuPreAgg" and is_join(node):
            children = node.get("Plans", []) or []
            build_sides.append(
                {
                    "node_id": node_id,
                    "build_child": f"{node_id}.0" if children else None,
                    "probe_child": None,
                    "note": "fused outer side",
                }
            )

    return {
        "n_nodes": len(nodes),
        "gpu_nodes": sum(1 for _, cur in nodes if device(cur) == "gpu"),
        "gpu_executed_nodes": sum(
            device(cur) == "gpu" and (cur.get("Actual Loops") or 0) > 0
            for _, cur in nodes
        ),
        "gpu_providers": gpu_providers,
        "relations": sorted(relations),
        "join_count": sum(entry["kind"] == "join" for entry in observed["operators"]),
        "workers_planned": workers_planned,
        "workers_launched": workers_launched,
        "fusion_groups": [unit for unit in observed["fusion_groups"] if unit["fused"]],
        "build_sides": build_sides,
        "plan_sha256": plan_hash(root),
    }


def _actual_metrics(node: dict) -> dict:
    return {
        "actual_rows": node.get("Actual Rows"),
        "actual_loops": node.get("Actual Loops"),
        "actual_startup_ms": node.get("Actual Startup Time"),
        "actual_total_ms": node.get("Actual Total Time"),
    }


def node_records(root: dict) -> list[dict]:
    """保留每个物理节点的实际数据，耗时沿用 EXPLAIN 的每循环均值。"""
    out = []
    for node_id, node in walk(root):
        executed = (node.get("Actual Loops") or 0) > 0
        out.append(
            {
                "id": node_id,
                "type": node.get("Node Type"),
                "provider": provider(node),
                "relation": node.get("Relation Name"),
                "alias": node.get("Alias"),
                "device": device(node),
                "join_type": join_type(node),
                "relset": relset(node),
                "subtree_hash": subtree_hash(node),
                "workers_planned": _workers(node)[0],
                "workers_launched": _workers(node)[1],
                "plan_rows": node.get("Plan Rows"),
                "plan_width": node.get("Plan Width"),
                **_actual_metrics(node),
                "workers": [
                    {"number": worker.get("Worker Number"), **_actual_metrics(worker)}
                    for worker in node.get("Workers") or []
                ],
                "scan_engine": node.get("Scan-Engine"),
                "gpu_scan_counters": node.get("GPU Scan Counters") if executed else None,
                "gpu_cache": {
                    key: value for key, value in node.items()
                    if key == "GPU-Cache" or key.startswith("GPU-Cache [")
                },
                "gpu_cache_counters": {
                    key: value for key, value in node.items()
                    if executed and (key == "GPU-Cache Counters" or key.startswith("GPU-Cache Counters ["))
                },
                "gpu_pinned_buffer": node.get("GPU Pinned Buffer"),
                "gpu_pinned_counters": node.get("GPU Pinned Counters") if executed else None,
                "gpu_pinned_probe_counters": node.get("GPU Pinned Probe Counters") if executed else None,
                "gpu_join_buffer_usage": node.get("GpuJoin buffer usage"),
                "cpu_outer_serialized_bytes": node.get("CPU Outer Serialized Bytes"),
            }
        )
    return out


def fusion_map(root: dict) -> list[dict]:
    """按实际物理执行节点返回 GPU 逻辑算子的分组。"""
    return logical_plan(root)["fusion_groups"]
