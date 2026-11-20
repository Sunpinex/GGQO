#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11 改进版 TPC-DS 评估：模型候选 + 强解耦放置候选一起实测选优。

每条查询：原生 3 次；8 个模型探测各 1 次（先 EXPLAIN 预检，跳过无 GPU 计划的组合）；
模型最优候选复核 2 次；四种强解耦放置各 2 次；取实测最快，劣于原生则回退。
结果：results/stage11/tpcds_eval_improved.json
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path("/home/xsy/GGQO/repo")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ggqo import search  # noqa: E402
from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402
from ggqo.representation import QueryGraph  # noqa: E402

SRC = Path(__file__).resolve().parent.parent / "data" / "tpcds_queries"
TIMEOUT = "60s"


def run(env, sql, stmts):
    res = run_psql(env, "tpcds", stmts +
                   [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=120)
    if res.rc != 0:
        raise RuntimeError(res.err.strip().splitlines()[0][:100])
    return round(json.loads(res.out)[0]["Execution Time"], 1)


def gpu_nodes(env, sql, stmts):
    res = run_psql(env, "tpcds", stmts + [f"EXPLAIN (FORMAT JSON) {sql}"], timeout_s=60)
    if res.rc != 0:
        return None
    return json.dumps(json.loads(res.out)[0]["Plan"]).count("Gpu")


def prelude(tables, order, fusion, preagg, pinned):
    n = len(tables)
    scan = ";".join(f"scan:{i + 1}=gpu" for i in range(n))
    parts = [f"SET pg_strom.device_map = '{scan}'"]
    if n > 1:
        joins = ";".join("join:" + ",".join(str(k + 1) for k in order[:i + 1]) + "=gpu"
                         for i in range(1, n))
        parts.append(f"SET pg_strom.device_map = '{scan + ';' + joins}'")
        parts.append(f"SET pg_strom.join_order = "
                     f"'{','.join(str(k + 1) for k in order)}'")
    return [f"SET statement_timeout='{TIMEOUT}'"] + parts + [
        f"SET pg_strom.pinned_inner_buffer_threshold = '{pinned}'",
        "SET enable_mergejoin = 'off'", "SET enable_nestloop = 'off'",
        f"SET pg_strom.enable_fusion = '{'on' if fusion else 'off'}'",
        f"SET pg_strom.enable_gpupreagg = '{'on' if preagg else 'off'}'",
        "SET max_parallel_workers_per_gather = 0",
    ]


def main() -> int:
    env = load_env(ROOT / "configs/server.yaml")
    inv = json.loads((ROOT / "results/exp6_independent/tpcds_inventory.json").read_text())
    if len(sys.argv) > 1:
        names = json.loads(Path(sys.argv[1]).read_text())["queries"]
        out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else \
            ROOT / "results/exp6_independent/tpcds_eval_independent.json"
    else:
        names = [c["query"] for c in inv["cases"] if c["status"] == "simple"]
        out_path = ROOT / "results/exp6_independent/tpcds_eval_improved.json"
    graphs = json.loads((ROOT / "results/exp6_independent/tpcds_graphs.json").read_text())["graphs"]
    out = {"cases": []}
    if out_path.exists():
        prev = json.loads(out_path.read_text())
        out["cases"] = [c for c in prev.get("cases", []) if c.get("delta_pct") is not None]
    done = {c["query"] for c in out["cases"]}
    for name in names:
        if name in done:
            continue
        sql = (SRC / f"{name}.sql").read_text()
        g = graphs.get(name, {})
        if "tables" not in g:
            out["cases"].append({"query": name, "error": g.get("error", "no-graph")})
            continue
        tables = g["tables"]
        preds = {tuple(int(x) for x in key.split(",")): value
                 for key, value in g["preds"].items()}
        graph = QueryGraph(tables, preds)
        orders = search.enumerate_orders(graph)
        if not orders:
            out["cases"].append({"query": name, "tables": tables, "error": "no-order"})
            continue
        order = sorted(orders, key=lambda o: -len(o))[0]
        base = [f"SET statement_timeout='{TIMEOUT}'"]
        native = []
        for _ in range(2):
            try:
                native.append(run(env, sql, base))
            except Exception:
                continue
        if not native:
            out["cases"].append({"query": name, "error": "native-failed"})
            continue
        native_ms = round(statistics.median(native), 1)
        slow = native_ms > 300
        reps = 1 if slow else 2
        n0, h0, _ = result_digest(env, "tpcds", sql, base)

        probes = []
        for fusion in (False, True):
            for preagg in (False, True):
                for pinned in ("0",):
                    stmts = prelude(tables, order, fusion, preagg, pinned)
                    gpu = gpu_nodes(env, sql, stmts)
                    if not gpu:
                        continue
                    try:
                        probes.append({"fusion": fusion, "preagg": preagg,
                                       "pinned": pinned, "ms": run(env, sql, stmts),
                                       "stmts": stmts})
                    except Exception:
                        pass
        chosen = None
        if probes:
            best = min(probes, key=lambda p: p["ms"])
            vals = [run(env, sql, best["stmts"]) for _ in range(reps)]
            chosen = {"source": "model", "ms": round(statistics.median(vals), 1),
                      "extra": {k: best[k] for k in ("fusion", "preagg", "pinned")},
                      "stmts": best["stmts"]}
        b4 = {}
        for arm, extra in (("cpu", ["SET pg_strom.force_device = 'cpu'"]),
                           ("gpu", ["SET pg_strom.force_device = 'gpu'"]),
                           ("par_off", ["SET max_parallel_workers_per_gather = 0"]),
                           ("fusion_off", ["SET pg_strom.enable_fusion = 'off'"])):
            stmts = base + extra
            gpu = gpu_nodes(env, sql, stmts)
            if gpu is None or (arm == "gpu" and gpu == 0):
                b4[arm] = None
                continue
            try:
                vals = [run(env, sql, stmts) for _ in range(reps)]
                b4[arm] = round(statistics.median(vals), 1)
            except Exception:
                b4[arm] = None
        valid = {k: v for k, v in b4.items() if v}
        if valid:
            arm = min(valid, key=valid.get)
            if chosen is None or valid[arm] < chosen["ms"] - 1e-9:
                chosen = {"source": "b4:" + arm, "ms": valid[arm],
                          "extra": {"b4_arm": arm}, "stmts": base + {
                              "cpu": ["SET pg_strom.force_device = 'cpu'"],
                              "gpu": ["SET pg_strom.force_device = 'gpu'"],
                              "par_off": ["SET max_parallel_workers_per_gather = 0"],
                              "fusion_off": ["SET pg_strom.enable_fusion = 'off'"],
                          }[arm]}
        rec = {"query": name, "tables": tables, "native_ms": native_ms,
               "probes": len(probes), "b4": b4}
        if chosen:
            fallback = chosen["ms"] > native_ms
            final = native_ms if fallback else chosen["ms"]
            n1, h1, _ = result_digest(env, "tpcds", sql, chosen["stmts"])
            rec.update({"source": chosen["source"], "best": chosen["extra"],
                        "best_ms": chosen["ms"], "final_ms": final,
                        "delta_pct": round((final / native_ms - 1) * 100, 2),
                        "fallback": fallback,
                        "result_equal": (h0 == h1 and n0 == n1)})
        else:
            rec.update({"fallback": True, "delta_pct": 0.0, "reason": "no-candidate"})
        out["cases"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        out_path.write_text(
            json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
