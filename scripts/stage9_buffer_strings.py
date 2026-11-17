import json, subprocess
psql = "/home/xsy/.conda/envs/ggqo/bin/psql"
for q in ("14", "05"):
    sql = open(f"/home/xsy/GGQO/tpchgen/queries/tpch-{q}.sql").read().strip().rstrip(";")
    cmd = [psql, "-X", "-q", "-A", "-t", "-p", "5433", "-d", "tpch",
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
    print(q, vals)
