"""目标计划描述与比较器：把“请求的算子设备”与“实际计划”逐项比对。"""
from __future__ import annotations

JOIN_NODE_TYPES = {"Hash Join", "Nested Loop", "Merge Join"}


def op_type(node: dict) -> str:
    """把计划节点归成 scan / join / preagg / other。"""
    prov = node.get("provider")
    ntype = node.get("type", "")
    if prov == "GpuPreAgg":
        return "join" if node.get("join_type") else "preagg"
    if prov == "GpuJoin":
        return "join"
    if prov == "GpuScan":
        return "scan"
    if ntype in JOIN_NODE_TYPES:
        return "join"
    if ntype.endswith("Scan"):
        return "scan"
    return "other"


def parse_target(text: str) -> list[dict]:
    """解析目标串：scan:lineitem=cpu; join:lineitem,orders=gpu"""
    out = []
    for part in text.split(";"):
        part = part.strip()
        if not part:
            continue
        left, device = part.split("=", 1)
        optype, rels = left.split(":", 1)
        out.append({
            "optype": optype.strip(),
            "rels": sorted(r.strip() for r in rels.split(",") if r.strip()),
            "device": device.strip(),
        })
    return out


def compare(nodes: list[dict], target: list[dict]) -> dict:
    """逐条比对目标与实际节点。

    匹配规则：
      - 按 (optype, relset) 找候选；
      - 候选唯一时比设备；
      - 找不到候选时记 no_node，并说明可能被融合或没有对应路径。
    """
    results = []
    for item in target:
        cands = [n for n in nodes
                 if op_type(n) == item["optype"] and n["relset"] == item["rels"]]
        if not cands:
            results.append({
                **item,
                "match": False,
                "actual": None,
                "reason": "no_node: 该算子被融合进上层节点，或没有对应路径",
            })
            continue
        node = cands[0]
        results.append({
            **item,
            "match": node["device"] == item["device"],
            "actual": node["device"],
            "node_id": node["id"],
            "reason": "" if node["device"] == item["device"] else "device_mismatch",
        })
    return {
        "match": all(r["match"] for r in results),
        "items": results,
    }


def fallback_plan(native: dict, target: dict) -> dict:
    """目标未命中时的回退记录。"""
    return {
        "used": "native",
        "reason": "目标未命中，回退原生计划",
        "failed_items": [r for r in target["items"] if not r["match"]],
        "native_plan": native.get("plan_sha256"),
    }
