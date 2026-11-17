"""合法单步扰动：从实际计划与可注入能力清单枚举。"""
from __future__ import annotations

from .target import op_type


def enumerate_perturbations(nodes: list[dict], injectable_rels: set[str],
                            fusion: bool = True, parallel: bool = True) -> list[dict]:
    """枚举单步扰动。

    只对可注入的关系生成设备翻转；融合与并行各生成一个开关扰动。
    同一 (optype, relset) 只生成一次。
    """
    out = []
    seen = set()
    for node in nodes:
        kind = op_type(node)
        if kind not in ("scan", "join", "preagg"):
            continue
        rels = node["relset"]
        if not rels or not set(rels) & injectable_rels:
            continue
        key = (kind, tuple(rels))
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "kind": "device_flip",
            "optype": kind,
            "rels": rels,
            "from": node["device"],
            "to": "cpu" if node["device"] == "gpu" else "gpu",
        })
    if fusion:
        out.append({"kind": "fusion_toggle", "from": "on", "to": "off"})
    if parallel:
        out.append({"kind": "parallel_toggle", "from": "on", "to": "off"})
    return out
