"""计划描述：节点身份、结构摘要、计划指纹。"""
from __future__ import annotations

import hashlib
import json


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


def summarize(root: dict) -> dict:
    nodes = list(walk(root))
    gpu_providers: dict[str, int] = {}
    relations: set[str] = set()
    workers_planned = 0
    workers_launched = 0
    join_count = 0
    fusion_groups = []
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
        if is_join(node):
            join_count += 1

        if prov == "GpuPreAgg":
            members = [nid for nid, cur in walk(node, node_id) if device(cur) == "gpu"]
            fusion_groups.append({"id": node_id, "members": members})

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
        "join_count": join_count,
        "workers_planned": workers_planned,
        "workers_launched": workers_launched,
        "fusion_groups": fusion_groups,
        "build_sides": build_sides,
        "plan_sha256": plan_hash(root),
    }


def node_records(root: dict) -> list[dict]:
    out = []
    for node_id, node in walk(root):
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
                "actual_rows": node.get("Actual Rows"),
                "actual_loops": node.get("Actual Loops"),
                "scan_engine": node.get("Scan-Engine"),
            }
        )
    return out


def fusion_map(root: dict) -> list[dict]:
    """把每个 GPU 逻辑节点归到唯一的物理执行单元。

    融合开启时，GpuPreAgg 及其 GPU 后代构成一个单元；
    其余 GPU 节点各自构成单元。返回单元列表，成员按节点编号排序。
    """
    nodes = {nid: node for nid, node in walk(root)}
    units: dict[str, dict] = {}
    covered: set[str] = set()
    for nid, node in nodes.items():
        if provider(node) == "GpuPreAgg":
            members = [mid for mid, cur in walk(node, nid) if device(cur) == "gpu"]
            units[nid] = {
                "physical_id": nid,
                "physical_provider": "GpuPreAgg",
                "members": members,
                "fused": True,
            }
            covered.update(members)
    for nid, node in nodes.items():
        if device(node) == "gpu" and nid not in covered:
            units[nid] = {
                "physical_id": nid,
                "physical_provider": provider(node),
                "members": [nid],
                "fused": False,
            }
    return [units[key] for key in sorted(units)]
