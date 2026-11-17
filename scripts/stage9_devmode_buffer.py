import json, subprocess
psql = "/home/xsy/.conda/envs/ggqo/bin/psql"
sql = open("/home/xsy/GGQO/tpchgen/queries/tpch-14.sql").read().strip().rstrip(";")
cmd = [psql, "-X", "-q", "-A", "-t", "-p", "5433", "-d", "tpch",
       "-c", "SET pg_strom.explain_developer_mode = on",
       "-c", "SET pg_strom.join_order = '1,2'",
       "-c", "EXPLAIN (ANALYZE, FORMAT JSON) " + sql]
out = subprocess.run(cmd, capture_output=True, text=True).stdout
doc = json.loads(out)[0]
vals = []
def walk(n):
    if n.get("GpuJoin buffer usage"):
        vals.append(n["GpuJoin buffer usage"])
    for c in n.get("Plans", []):
        walk(c)
walk(doc["Plan"])
print(vals)
