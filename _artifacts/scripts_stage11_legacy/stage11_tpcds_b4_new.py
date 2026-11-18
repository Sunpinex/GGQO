#!/usr/bin/env python3
"""阶段 11：新增 12 条 TPC-DS 的 B4 对照。"""
import json, re, statistics, sys
from pathlib import Path
ROOT = Path("/home/xsy/GGQO/repo")
sys.path.insert(0, str(ROOT / "src"))
from ggqo2.config import load_env
from ggqo2.db import result_digest, run_psql

env = load_env(ROOT / "configs/server.yaml")
names = [c["query"] for c in json.loads((ROOT / "results/stage11/tpcds_extra.json").read_text())]
CONFIGS = {"native": [], "cpu": ["SET pg_strom.force_device='cpu'"],
           "gpu": ["SET pg_strom.force_device='gpu'"],
           "par_off": ["SET max_parallel_workers_per_gather=0"],
           "fusion_off": ["SET pg_strom.enable_fusion='off'"]}
out = {"cases": []}
for name in names:
    sql = (Path("/tmp/tpcds_queries") / f"{name}.sql").read_text()
    sql = re.sub(r"([+-])\s+([0-9]+)\s+days", r"\1 interval '\2 days'", sql, flags=re.I).strip().rstrip(";")
    head = re.split(r"\bwhere\b", sql, maxsplit=1, flags=re.I)[0]
    m = re.search(r"\bfrom\b(.*)", head, flags=re.I | re.S)
    tabs = []
    for item in m.group(1).split(","):
        t = re.match(r"\s*([a-z_][a-z0-9_]*)", item.strip(), re.I)
        if t and t.group(1).lower() not in ("where","group","order","having","limit"):
            tabs.append(t.group(1).lower())
    scan = ";".join(f"scan:{i+1}=gpu" for i in range(len(tabs)))
    pre = [f"SET pg_strom.device_map='{scan}'", "SET statement_timeout='300s'"]
    cand = {}
    for cfg, extra in CONFIGS.items():
        try:
            vals = []
            for _ in range(3):
                r = run_psql(env, "tpcds", pre + extra + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=600)
                if r.rc != 0 or not r.out.strip():
                    raise RuntimeError(r.err[:80])
                vals.append(json.loads(r.out)[0]["Execution Time"])
            cand[cfg] = round(statistics.median(vals), 1)
        except Exception:
            cand[cfg] = None
    valid = {k: v for k, v in cand.items() if v}
    best = min(valid, key=lambda k: valid[k]) if valid else None
    rec = {"query": name, "native_ms": cand.get("native"), "b4_ms": valid[best] if best else None,
           "b4_config": best, "candidates": cand,
           "b4_delta_pct": round((valid[best]/cand["native"]-1)*100, 2) if best and cand.get("native") else None}
    out["cases"].append(rec)
    print(json.dumps(rec, ensure_ascii=False), flush=True)
(ROOT / "results/stage11/tpcds_b4_new.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
