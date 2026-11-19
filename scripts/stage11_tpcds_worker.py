#!/usr/bin/env python3
"""阶段 11：单条 TPC-DS 查询执行（独立进程，输出一行 JSON）。"""
import json, re, sys, statistics
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ggqo.config import load_env
from ggqo.db import result_digest, run_psql

env = load_env(ROOT / "configs/server.yaml")
q = sys.argv[1]
sql = Path(__file__).resolve().parent.parent / "data" / "tpcds_queries" / f"{q}.sql".read_text()
sql = re.sub(r"([+-])\s+([0-9]+)\s+days", r"\1 interval '\2 days'", sql, flags=re.I).strip().rstrip(";")
head = re.split(r"\bwhere\b", sql, maxsplit=1, flags=re.I)[0]
m = re.search(r"\bfrom\b(.*)", head, flags=re.I | re.S)
tabs = []
for item in m.group(1).split(","):
    t = re.match(r"\s*([a-z_][a-z0-9_]*)", item.strip(), re.I)
    if t and t.group(1).lower() not in ("where","group","order","having","limit"):
        tabs.append(t.group(1).lower())
scan = ";".join(f"scan:{i+1}=gpu" for i in range(len(tabs)))
base = ["SET statement_timeout='300s'"]
def ms(stmts):
    r = run_psql(env, "tpcds", stmts + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=600)
    if r.rc != 0 or not r.out.strip():
        raise RuntimeError(f"rc={r.rc} {r.err[:100]}")
    return json.loads(r.out)[0]["Execution Time"], json.loads(r.out)[0]["Plan"]
native = statistics.median([ms(base)[0] for _ in range(3)])
probes = []
for fusion in (False, True):
    for preagg in (False, True):
        for pinned in ("0","2MB"):
            stmts = [f"SET pg_strom.device_map = '{scan}'",
                     f"SET pg_strom.pinned_inner_buffer_threshold = '{pinned}'",
                     "SET pg_strom.enable_fusion = '%s'" % ("on" if fusion else "off"),
                     "SET pg_strom.enable_gpupreagg = '%s'" % ("on" if preagg else "off"),
                     "SET max_parallel_workers_per_gather = 0",
                     "SET statement_timeout='300s'"]
            try:
                v, plan = ms(stmts)
                probes.append({"fusion": fusion, "preagg": preagg, "pinned": pinned,
                               "ms": v, "gpu": json.dumps(plan).count("Gpu"), "stmts": stmts})
            except Exception as exc:
                probes.append({"error": str(exc)[:80]})
ok = [p for p in probes if p.get("ms") and p.get("gpu", 0) > 0]
rec = {"query": q, "native_ms": round(native, 1), "gpu_probes": len(ok)}
if ok:
    best = min(ok, key=lambda p: p["ms"])
    vals = [ms(best["stmts"])[0] for _ in range(3)]
    warm = round(statistics.median(vals), 1)
    n0, h0, _ = result_digest(env, "tpcds", sql, base)
    n1, h1, _ = result_digest(env, "tpcds", sql, best["stmts"])
    rec.update({"best_ms": warm, "delta_pct": round((warm/native-1)*100, 2),
                "fallback": warm > native, "result_equal": h0 == h1 and n0 == n1})
else:
    rec.update({"fallback": True, "reason": "no-gpu-plan"})
print(json.dumps(rec, ensure_ascii=False))
