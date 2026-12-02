#!/usr/bin/env python3
"""阶段 11 步骤 11.1–11.3：正式盲测集（43 条）静态能力清点、纯 CPU 参照与统计功效复算。

严格遵守《实验设计》§11.2–§11.3 规则：
1. 必须显式传入 --allow-test 才放行正式盲测集（经由 ggqo.splits.assert_allowed 校验）；
2. 严禁修改任何阶段 5–10 冻结配置、模型或搜索器；单表 EXPLAIN 规划缓存仅写入本次 --out 目录；
3. 对全部 43 条测试集查询（20 TPC-DS + 23 JOB）逐条做：
   - 预注册静态形状与能力规则检查（平坦内连接、构图连通性、DecodeLimits(12, 100000)、
     TOAST 禁 GPU 表识别、GPU 聚合预检规则）；
   - 纯 CPU 参照执行（max_parallel_workers_per_gather=0, pg_strom.enabled=off, 30s 超时）
     获取结果摘要 (n, hash)、执行耗时与逻辑计划；
   - 对符合联合搜索构图条件的查询采集单表普通 EXPLAIN（非 ANALYZE）基数/行宽缓存；
4. 按实际可覆盖目标子集样本量重新做配对 Wilcoxon 功效模拟（§9.4 / §11.3 第 2 步）。
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.costmodel import load_catalog_stats  # noqa: E402
from ggqo.db import explain_json, result_digest, run_psql  # noqa: E402
from ggqo.representation import (  # noqa: E402
    DecodeLimits,
    build_query_graph_from_sql,
    check_decode_limits,
    encode_explain_plan,
    load_column_stats,
)
from ggqo.splits import assert_allowed, load_splits  # noqa: E402

SPLITS_PATH = ROOT / "configs" / "splits.json"
CAP_MASK_PATH = ROOT / "results" / "stage5" / "frozen" / "capability-mask.json"
CATALOG_PATH = ROOT / "configs" / "catalog_stats.json"
COL_STATS_PATH = ROOT / "configs" / "stage8_column_stats.json"


def _sql_path_for(bench: str, qid: int) -> Path:
    if bench == "tpcds":
        return ROOT / "data" / "tpcds_queries" / f"query{qid}.sql"
    if bench == "job":
        return ROOT / "data" / "job_queries" / f"job-{qid:03d}.sql"
    if bench == "tpch":
        return ROOT / "data" / "tpch_queries" / f"tpch-{qid:02d}.sql"
    raise ValueError(f"Unknown bench: {bench}")


def _static_sql_shape(sql: str) -> dict[str, Any]:
    """按阶段 5 预注册静态规则检查 SQL 形状（不依赖执行结果）。"""
    clean = re.sub(r"--[^\n]*", " ", sql)
    clean = re.sub(r"/\*.*?\*/", " ", clean, flags=re.S).strip()
    stmts = [s.strip() for s in clean.split(";") if s.strip()]
    low = " " + re.sub(r"\s+", " ", clean.lower()) + " "

    reasons: list[str] = []
    if len(stmts) != 1:
        reasons.append(f"multi_statement:{len(stmts)}")
    if re.search(r"\bwith\b", low):
        reasons.append("cte_with")
    if re.search(r"\b(union|intersect|except)\b", low):
        reasons.append("set_op")
    if re.search(r"\b(left|right|full)\s+(outer\s+)?join\b", low):
        reasons.append("outer_join")
    if re.search(r"\b(exists|not\s+exists)\b", low):
        reasons.append("semi_anti_exists")
    if re.search(r"\bover\s*\(", low):
        reasons.append("window_fn")
    if re.search(r"\brollup\b|\bcube\b|\bgrouping\s+sets\b", low):
        reasons.append("grouping_sets")
    # 检测 FROM/WHERE 中的标量或表子查询（多于一个 SELECT）
    n_selects = len(re.findall(r"\bselect\b", low))
    if n_selects > 1:
        reasons.append(f"nested_select:{n_selects}")

    return {
        "flat_inner_eligible": len(reasons) == 0,
        "static_exclusion_reasons": reasons,
        "n_selects": n_selects,
    }


def _simulate_wilcoxon_power(
    n: int,
    *,
    median_drop: float = 0.15,
    sigmas: tuple[float, ...] = (0.15, 0.30, 0.50),
    alpha: float = 0.05,
    trials: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """按 §9.4 同口径对实际样本量 n 做单侧配对 Wilcoxon 功效模拟（对数正态配对差）。"""
    if n < 5:
        return {"n": n, "note": "n < 5, insufficient for Wilcoxon alpha=0.05"}
    mu = -math.log(1.0 - median_drop)  # >0 表示候选更快
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {"n": n, "median_drop": median_drop, "alpha_one_sided": alpha, "power_by_sigma": {}}
    for s in sigmas:
        hits = 0
        samples = rng.normal(loc=mu, scale=s, size=(trials, n))
        for i in range(trials):
            p = float(wilcoxon(samples[i], alternative="greater").pvalue)
            if p < alpha:
                hits += 1
        out["power_by_sigma"][f"sigma_{s:.2f}"] = round(hits / trials, 4)
    return out


def _run_cpu_ref(env: Any, bench: str, sql: str, timeout_s: int) -> dict[str, Any]:
    """按阶段 5 冻结口径采集纯 CPU（w=0, pg_strom=off）参照计划、耗时与结果摘要。"""
    prelude = [
        "SET jit = off",
        "SET pg_strom.enabled = off",
        "SET max_parallel_workers_per_gather = 0",
        f"SET statement_timeout = '{timeout_s}s'",
    ]
    t0 = time.perf_counter()
    stmt = f"EXPLAIN (ANALYZE, FORMAT JSON, VERBOSE, BUFFERS) {sql.strip().rstrip(';')}"
    res = run_psql(env, bench, prelude + [stmt], timeout_s=timeout_s + 10)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if res.rc != 0 or not res.out.strip():
        return {
            "status": "timeout" if ("timeout" in res.err.lower() or res.rc == 124) else "error",
            "error": res.err.strip()[:300],
            "wall_ms": round(wall_ms, 2),
        }
    doc = json.loads(res.out)[0]
    exec_ms = float(doc.get("Execution Time", wall_ms))
    plan_ms = float(doc.get("Planning Time", 0.0))

    # 再跑一次取纯 CPU 归一化结果摘要
    try:
        n_rows, digest_h, r_dig = result_digest(env, bench, sql, prelude)
        dig_ok = (r_dig.rc == 0)
    except Exception as exc:
        return {
            "status": "error",
            "error": f"digest_error: {exc}",
            "execution_ms": round(exec_ms, 3),
            "planning_ms": round(plan_ms, 3),
            "plan": doc,
        }

    return {
        "status": "ok" if dig_ok else "error",
        "execution_ms": round(exec_ms, 3),
        "planning_ms": round(plan_ms, 3),
        "result": {"n": int(n_rows), "hash": int(digest_h)},
        "plan": doc,
    }


def _collect_single_table_scans(env: Any, bench: str, g: Any) -> dict[str, dict[str, float]]:
    scans: dict[str, dict[str, float]] = {}
    for alias in g.relations:
        tbl = g.table_names[alias]
        lpreds = g.local_predicates.get(alias, [])
        where_clause = f" WHERE {' AND '.join(lpreds)}" if lpreds else ""
        sql1 = f"SELECT 1 FROM {tbl} AS {alias}{where_clause}"
        doc, res = explain_json(
            env,
            bench,
            sql1,
            ["SET jit = off", "SET max_parallel_workers_per_gather = 0", "SET pg_strom.enabled = off"],
            analyze=False,
        )
        assert res.rc == 0
        p = doc["Plan"] if "Plan" in doc else doc
        scans[alias] = {
            "plan_rows": float(p.get("Plan Rows", g.base_rows[alias])),
            "width": float(p.get("Plan Width", g.widths[alias])),
        }
    return scans


def _probe_gpu_preagg_supported(env: Any, bench: str, sql: str) -> bool:
    """用单次轻量普通 EXPLAIN（非 ANALYZE）检查宿主原生是否允许该查询 GPU 预聚合（预注册静态能力探测）。"""
    prelude = [
        "SET jit = off",
        "SET pg_strom.enabled = on",
        "SET pg_strom.enable_gpupreagg = on",
        "SET pg_strom.cpu_fallback = off",
        "SET max_parallel_workers_per_gather = 0",
        "SET pg_strom.gpu_setup_cost = 0",
        "SET pg_strom.gpu_operator_cost = 0",
        "SET pg_strom.gpu_tuple_cost = 0",
        "SET statement_timeout = '15s'",
    ]
    try:
        doc, res = explain_json(env, bench, sql, prelude, analyze=False)
        if res.rc != 0:
            return False
        text = json.dumps(doc)
        return "GpuPreAgg" in text
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-test", action="store_true", required=True, help="Explicitly unlock Stage 11 formal test split")
    ap.add_argument("--out", required=True, help="Output directory under results_local/stage11/")
    ap.add_argument("--queries", default="", help="Optional comma-separated subset for single-query verify (e.g. job:9)")
    ap.add_argument("--timeout-s", type=int, default=30)
    args = ap.parse_args()

    if not args.allow_test:
        raise SystemExit("Must pass --allow-test to unlock Stage 11 test cohort")

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0_all = time.perf_counter()

    splits_data = load_splits(SPLITS_PATH)
    env = load_env(ROOT / "configs" / "local.yaml")
    catalog_stats = load_catalog_stats(CATALOG_PATH)
    column_stats = load_column_stats(COL_STATS_PATH)
    cap_mask = json.loads(CAP_MASK_PATH.read_text(encoding="utf-8"))
    limits = DecodeLimits()

    # 收集全部 43 条正式盲测集查询
    all_test_qids: list[str] = []
    for b in ("tpch", "tpcds", "job"):
        qs = sorted([int(k) for k, v in splits_data["splits"][b].items() if v == "test"])
        for q in qs:
            assert_allowed(splits_data, b, str(q), allow_test=True)
            all_test_qids.append(f"{b}:{q}")

    if args.queries.strip():
        req = [x.strip() for x in args.queries.split(",") if x.strip()]
        for qk in req:
            b, qn = qk.split(":")
            assert assert_allowed(splits_data, b, qn, allow_test=True) == "test", f"{qk} is not in test split!"
        target_qids = req
    else:
        target_qids = all_test_qids

    manifest_rows: list[dict[str, Any]] = []
    cpu_ref_rows: list[dict[str, Any]] = []
    test_base_scans: dict[str, dict[str, dict[str, float]]] = {}
    test_preagg_mask: dict[str, bool] = {}

    for idx, qk in enumerate(target_qids, 1):
        bench, qnum = qk.split(":")
        qid_int = int(qnum)
        sql_path = _sql_path_for(bench, qid_int)
        sql = sql_path.read_text(encoding="utf-8")
        shape = _static_sql_shape(sql)

        # 1. 尝试静态构图（仅对平坦内连接查询）
        graph_ok = False
        graph_err = None
        n_rels = 0
        n_edges = 0
        limits_ok = False
        spanning_trees = 0
        has_toast_table = False
        has_agg = False
        gpu_preagg_allowed = False
        g = None

        if shape["flat_inner_eligible"]:
            try:
                g = build_query_graph_from_sql(
                    sql,
                    bench=bench,
                    query_id=qnum,
                    catalog_stats=catalog_stats,
                    column_stats=column_stats,
                    capability_mask=cap_mask,
                )
                n_rels = g.n
                n_edges = len(g.predicates)
                has_agg = bool(g.has_aggregation)
                has_toast_table = any(not g.can_scan_on_gpu(a) for a in g.relations)
                limits_ok, limit_probs, spanning_trees = check_decode_limits(g, limits)
                graph_ok = (g.n >= 2 and limits_ok)
                if not limits_ok:
                    graph_err = f"exceeds_decode_limits:{','.join(limit_probs)}"
            except Exception as exc:
                graph_err = str(exc)[:200]

        # 2. 纯 CPU 参照执行（全部 43 条均执行，以便完整报告全集覆盖与基线延迟）
        cpu_res = _run_cpu_ref(env, bench, sql, timeout_s=args.timeout_s)
        cpu_ok = (cpu_res["status"] == "ok")
        cpu_tree_encodable = False

        if graph_ok and g is not None and cpu_ok:
            # 3. 采集单表纯规划 EXPLAIN 估计与 GPU 预聚合静态能力探测
            try:
                test_base_scans[qk] = _collect_single_table_scans(env, bench, g)
                if has_agg:
                    gpu_preagg_allowed = _probe_gpu_preagg_supported(env, bench, sql)
                test_preagg_mask[qk] = gpu_preagg_allowed
                # 验证纯 CPU 计划能否无损编码为 DiscretePlan（强解耦基线前置条件）
                dp_cpu = encode_explain_plan(g, cpu_res["plan"])
                cpu_tree_encodable = bool(dp_cpu.legal)
            except Exception as exc:
                graph_err = f"scan_or_encode_err:{str(exc)[:180]}"
                cpu_tree_encodable = False

        tier = (
            "joint_injection_eligible"
            if (graph_ok and cpu_ok and cpu_tree_encodable)
            else ("native_cost_only" if cpu_ok else "cpu_ref_failed")
        )

        row = {
            "query_id": qk,
            "bench": bench,
            "id": qid_int,
            "split": "test",
            "sql": str(sql_path.relative_to(ROOT)),
            "tier": tier,
            "flat_inner_eligible": shape["flat_inner_eligible"],
            "static_exclusion_reasons": shape["static_exclusion_reasons"],
            "graph_ok": graph_ok,
            "graph_error": graph_err,
            "n_relations": n_rels,
            "n_edges": n_edges,
            "spanning_trees": spanning_trees,
            "limits_ok": limits_ok,
            "has_toast_table": has_toast_table,
            "has_aggregation": has_agg,
            "gpu_preagg_allowed": gpu_preagg_allowed,
            "cpu_status": cpu_res["status"],
            "cpu_exec_ms": cpu_res.get("execution_ms"),
            "cpu_tree_encodable": cpu_tree_encodable,
            "cpu_digest": cpu_res.get("result"),
        }
        manifest_rows.append(row)

        if cpu_ok:
            cpu_ref_rows.append({
                "query": {"bench": bench, "id": qid_int, "split": "test", "sql": sql, "path": str(sql_path.relative_to(ROOT))},
                "timing": {"execution_ms": cpu_res["execution_ms"], "planning_ms": cpu_res["planning_ms"]},
                "result": cpu_res["result"],
                "actual": {"plan": cpu_res["plan"]},
            })

        print(
            f"[{idx:2d}/{len(target_qids)}] {qk:9s} | tier={tier:24s} | n={n_rels:2d} toast={int(has_toast_table)} "
            f"preagg={int(gpu_preagg_allowed)} | cpu={cpu_res['status']:7s} {str(cpu_res.get('execution_ms') or '-'):>8s}ms "
            f"{'' if not shape['static_exclusion_reasons'] else shape['static_exclusion_reasons']}",
            flush=True,
        )

    # 写出清单、纯 CPU 参照与单表纯规划缓存
    with (out_dir / "cpu_reference.jsonl").open("w", encoding="utf-8") as fh:
        for r in cpu_ref_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "test_base_scans.json").write_text(
        json.dumps({"schema": "ggqo.stage11.test-base-scans.v1", "queries": test_base_scans}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "test_preagg_mask.json").write_text(
        json.dumps({"schema": "ggqo.stage11.test-preagg-mask.v1", "gpu_preagg_allowed": test_preagg_mask}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 分层统计与功效复算（§11.3 第 2–3 步）
    eligible = [r for r in manifest_rows if r["tier"] == "joint_injection_eligible"]
    native_only = [r for r in manifest_rows if r["tier"] == "native_cost_only"]
    cpu_failed = [r for r in manifest_rows if r["tier"] == "cpu_ref_failed"]
    elig_tpcds = [r for r in eligible if r["bench"] == "tpcds"]
    elig_job = [r for r in eligible if r["bench"] == "job"]

    power_audit = {
        "eligible_all": _simulate_wilcoxon_power(len(eligible)),
        "eligible_tpcds": _simulate_wilcoxon_power(len(elig_tpcds)),
        "eligible_job": _simulate_wilcoxon_power(len(elig_job)),
        "full_test_cpu_ok": _simulate_wilcoxon_power(len(eligible) + len(native_only)),
    }

    summary = {
        "schema": "ggqo.stage11.test-coverage.v1",
        "wall_clock_s": round(time.perf_counter() - t0_all, 2),
        "total_test_queries": len(manifest_rows),
        "counts": {
            "joint_injection_eligible": len(eligible),
            "native_cost_only": len(native_only),
            "cpu_ref_failed": len(cpu_failed),
            "by_bench": {
                b: {
                    "total": sum(1 for r in manifest_rows if r["bench"] == b),
                    "joint_injection_eligible": sum(1 for r in eligible if r["bench"] == b),
                    "native_cost_only": sum(1 for r in native_only if r["bench"] == b),
                    "cpu_ref_failed": sum(1 for r in cpu_failed if r["bench"] == b),
                }
                for b in ("tpcds", "job")
            },
        },
        "cohorts": {
            "joint_injection_eligible": [r["query_id"] for r in eligible],
            "native_cost_only": [r["query_id"] for r in native_only],
            "cpu_ref_failed": [r["query_id"] for r in cpu_failed],
        },
        "power_recheck": power_audit,
        "queries": manifest_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"\nDONE in {summary['wall_clock_s']:.1f}s | total={len(manifest_rows)}, "
        f"joint_eligible={len(eligible)} (tpcds={len(elig_tpcds)}, job={len(elig_job)}), "
        f"native_only={len(native_only)}, cpu_failed={len(cpu_failed)}",
        flush=True,
    )
    print("Power recheck (15% median drop, one-sided Wilcoxon alpha=0.05):")
    for k, pv in power_audit.items():
        print(f"  {k:20s} (n={pv['n']:2d}): {pv.get('power_by_sigma', pv.get('note'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
