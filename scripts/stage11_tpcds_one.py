#!/usr/bin/env python3
"""阶段 11：单条 TPC-DS 查询执行（带错误记录）。"""
import json, re, sys, statistics
from pathlib import Path
ROOT = Path("/home/xsy/GGQO/repo")
sys.path.insert(0, str(ROOT / "src"))
from ggqo2.config import load_env
from ggqo2.db import run_psql

env = load_env(ROOT / "configs/server.yaml")
q = sys.argv[1]
sql = Path(f"/tmp/tpcds_queries/{q}.sql").read_text()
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
r = run_psql(env, "tpcds", base + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=600)
print("native rc=", r.rc, "outlen=", len(r.out), "err=", r.err[:200].replace("\n"," "))
if r.rc == 0 and r.out.strip():
    print("native_ms=", json.loads(r.out)[0]["Execution Time"])
    for fusion in (False, True):
        for preagg in (False, True):
            for pinned in ("0","2MB"):
                stmts = [f"SET pg_strom.device_map = '{scan}'",
                         f"SET pg_strom.pinned_inner_buffer_threshold = '{pinned}'",
                         "SET pg_strom.enable_fusion = '%s'" % ("on" if fusion else "off"),
                         "SET pg_strom.enable_gpupreagg = '%s'" % ("on" if preagg else "off"),
                         "SET max_parallel_workers_per_gather = 0",
                         "SET statement_timeout='300s'"]
                x = run_psql(env, "tpcds", stmts + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=600)
                print(fusion, preagg, pinned, "rc=", x.rc, "outlen=", len(x.out), "err=", x.err[:120].replace("\n"," "))
