#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 5：逐逻辑节点到融合物理节点的映射。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402
from ggqo.plan import device, fusion_map, provider, walk  # noqa: E402

TPCH = Path("/home/xsy/GGQO/tpchgen/queries")
QUERIES = [("tpch_q5", 5), ("tpch_q9", 9), ("tpch_q10", 10)]


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuned = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()]

    out = {}
    for qid, num in QUERIES:
        sql = (TPCH / f"tpch-{num:02d}.sql").read_text(encoding="utf-8")
        for label, prelude in (("fusion_on", []), ("fusion_off", ["SET pg_strom.enable_fusion = off"])):
            res = run_psql(env, "tpch", base + prelude +
                           [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=120)
            if res.rc != 0:
                out[f"{qid}_{label}"] = {"error": res.err.strip()[:120]}
                continue
            plan = json.loads(res.out)[0]["Plan"]
            nodes = {nid: node for nid, node in walk(plan)}
            units = fusion_map(plan)
            for unit in units:
                unit["members"] = [
                    {"id": mid, "type": nodes[mid].get("Node Type"),
                     "provider": provider(nodes[mid]),
                     "relation": nodes[mid].get("Relation Name"),
                     "ms": nodes[mid].get("Actual Total Time")}
                    for mid in unit["members"]]
                unit["total_ms"] = round(sum((m["ms"] or 0) for m in unit["members"]), 3)
            gpu_ids = [nid for nid, node in nodes.items() if device(node) == "gpu"]
            covered = [m["id"] for u in units for m in u["members"]]
            out[f"{qid}_{label}"] = {
                "units": units,
                "gpu_nodes": gpu_ids,
                "covered": covered,
                "coverage_ok": sorted(gpu_ids) == sorted(covered) and len(covered) == len(set(covered)),
            }
            print(qid, label, "units", len(units), "gpu", len(gpu_ids),
                  "coverage", out[f"{qid}_{label}"]["coverage_ok"], flush=True)

    p = ROOT / "results" / "stage5" / "fusion_map.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
