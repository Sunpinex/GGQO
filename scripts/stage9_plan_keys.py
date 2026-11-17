import json, subprocess, sys
psql = "/home/xsy/.conda/envs/ggqo/bin/psql"
sql = open("/home/xsy/GGQO/tpchgen/queries/tpch-10.sql").read().strip().rstrip(";")
cmd = [psql, "-X", "-q", "-A", "-t", "-p", "5433", "-d", "tpch",
       "-c", "SET pg_strom.enable_gpupreagg='off'",
       "-c", "EXPLAIN (ANALYZE, FORMAT JSON) " + sql]
out = subprocess.run(cmd, capture_output=True, text=True)
doc = json.loads(out.stdout)[0]
keys = set()
def walk(node):
    for k, v in node.items():
        if any(s in k.lower() for s in ("transfer", "buffer", "usage", "dma")):
            keys.add((k, str(v)[:80]))
        if isinstance(v, dict):
            walk(v)
        elif isinstance(v, list):
            for x in v:
                if isinstance(x, dict):
                    walk(x)
walk(doc["Plan"])
for k, v in sorted(keys):
    print(k, "=", v)
