#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：并发干扰与重叠关系。"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402

TPCH = Path("/home/xsy/GGQO/tpchgen/queries")
PATTERNS = [
    ("q9", ["q9"]),
    ("q9x2", ["q9", "q9"]),
    ("q9x3", ["q9", "q9", "q9"]),
    ("q9x4", ["q9", "q9", "q9", "q9"]),
    ("q10", ["q10"]),
    ("q10x2", ["q10", "q10"]),
    ("q10x3", ["q10", "q10", "q10"]),
    ("q10x4", ["q10", "q10", "q10", "q10"]),
    ("q9_q10", ["q9", "q10"]),
    ("q9x2_q10", ["q9", "q9", "q10"]),
]
REPS = 2


def start(env, sql, prelude):
    cmd = [env.psql, "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1",
           "-p", str(env.port), "-d", "tpch"]
    for stmt in prelude + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"]:
        cmd += ["-c", stmt]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def finish(proc):
    out, err = proc.communicate()
    if proc.returncode != 0:
        return {"error": err.strip()[:100]}
    return {"ms": json.loads(out)[0].get("Execution Time")}


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuned = json.loads((ROOT / "results/exp1_structure_gap/tuning_summary.json").read_text())
    prelude = ["SET statement_timeout = '120s'"] + [
        f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()]
    texts = {"q9": (TPCH / "tpch-09.sql").read_text(),
             "q10": (TPCH / "tpch-10.sql").read_text()}

    out = {"patterns": []}
    for name, members in PATTERNS:
        for rep in range(REPS):
            t0 = time.time()
            procs = [start(env, texts[m], prelude) for m in members]
            results = [finish(p) for p in procs]
            wall = round((time.time() - t0) * 1000, 1)
            out["patterns"].append({"pattern": name, "members": members, "rep": rep,
                                    "wall_ms": wall, "results": results})
            print(name, rep, wall, [r.get("ms") for r in results], flush=True)

    base = {}
    for name in ("q9", "q10"):
        vals = [p["results"][0]["ms"] for p in out["patterns"]
                if p["pattern"] == name and p["results"][0].get("ms")]
        base[name] = statistics.median(vals) if vals else None

    factors = {}
    for name, members in PATTERNS:
        if name in ("q9", "q10"):
            continue
        vals = [r["ms"] for p in out["patterns"] if p["pattern"] == name
                for r in p["results"] if r.get("ms")]
        if vals and members:
            factors[name] = round(statistics.median(vals) / base[members[0]], 3)

    out["isolated_ms"] = base
    out["interference_factors"] = factors
    p = ROOT / "results" / "exp2_cost_model" / "concurrency_model.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"isolated": base, "factors": factors}, ensure_ascii=False))
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
