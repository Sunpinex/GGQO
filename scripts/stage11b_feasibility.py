#!/usr/bin/env python3
import json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ggqo.config import load_env
from ggqo.db import result_digest, run_psql

env = load_env(ROOT / "configs/server.yaml")
inv = json.loads((ROOT / "results/stage11/tpcds_inventory.json").read_text())
hold = set(json.loads((ROOT / "results/stage11/holdout.json").read_text(encoding="utf-8-sig"))["held_out"])
pool = [c["query"] for c in inv["cases"] if c["status"] != "simple" and c["query"] not in hold]
out = []
for name in pool:
    sql = Path(__file__).resolve().parent.parent / "data" / "tpcds_queries" / f"{name}.sql".read_text()
    sql = re.sub(r"([+-])\s+([0-9]+)\s+days", r"\1 interval '\2 days'", sql, flags=re.I).strip().rstrip(";")
    head = re.split(r"\bwhere\b", sql, maxsplit=1, flags=re.I)[0]
    m = re.search(r"\bfrom\b(.*)", head, flags=re.I | re.S)
    tabs = []
    if m:
        for item in m.group(1).split(","):
            t = re.match(r"\s*([a-z_][a-z0-9_]*)", item.strip(), re.I)
            if t and t.group(1).lower() not in ("where","group","order","having","limit"):
                tabs.append(t.group(1).lower())
    scan = ";".join(f"scan:{i+1}=gpu" for i in range(len(tabs)))
    rec = {"query": name, "tables": len(tabs)}
    try:
        n0, h0, _ = result_digest(env, "tpcds", sql, ["SET statement_timeout='300s'"])
        rec["native_ok"] = True
    except Exception as exc:
        rec["error"] = str(exc)[:80]
        out.append(rec); print(json.dumps(rec, ensure_ascii=False)); continue
    stmts = [f"SET pg_strom.device_map='{scan}'", "SET pg_strom.enable_fusion='on'",
             "SET pg_strom.enable_gpupreagg='on'", "SET max_parallel_workers_per_gather=0",
             "SET statement_timeout='300s'"]
    try:
        r = run_psql(env, "tpcds", stmts + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=600)
        rec["rc"] = r.rc
        if r.rc == 0 and r.out.strip():
            plan = json.loads(r.out)[0]["Plan"]
            rec["gpu"] = json.dumps(plan).count("Gpu")
            n1, h1, _ = result_digest(env, "tpcds", sql, stmts)
            rec["equal"] = (h0 == h1 and n0 == n1)
        else:
            rec["err"] = r.err[:100]
    except Exception as exc:
        rec["err"] = str(exc)[:100]
    out.append(rec)
    print(json.dumps(rec, ensure_ascii=False))
print(json.dumps({"total": len(out),
                  "gpu": sum(1 for r in out if r.get("gpu", 0) > 0),
                  "equal": sum(1 for r in out if r.get("equal")),
                  "errors": sum(1 for r in out if r.get("error") or r.get("err"))}))
(ROOT / "results/exp4_joint_search").mkdir(exist_ok=True)
(ROOT / "results/exp4_joint_search/feasibility.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
