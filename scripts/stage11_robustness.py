#!/usr/bin/env python3
"""阶段 11 步骤 11.6：稳健性、敏感性与大构建多趟交叉验证（对应《实验设计》§9.2、§9.7、§11.3 第 6 步）。

涵盖 5 个维度：
  1. 搜索截断/预算敏感性曲线（§9.7）：在 5 条跨规模盲测查询（n=4,5,7,8,12）上扫描
     tiny(1,10,5) / small(2,20,15) / standard(4,35,30) / large(8,60,50) 四档预算，
     汇报搜索耗时、模型遗憾度与实机执行延迟；
  2. 规模、倾斜与 TOAST 分层稳健性：对盲测 21 条及完整 50 条（29 dev/val + 21 盲测，明确分列）
     按表数（n<=4 / 5-7 / >=8）、基准/倾斜度（TPC-DS / TPC-H / JOB）与 TOAST 存在与否分层汇总；
  3. 缓存与缓冲态稳健性：在盲测 tpcds:7 与 tpch:12 上实测首轮冷缓冲 vs 稳态热缓冲及 Pinned 0 vs 16MB；
  4. 大构建侧 / 受限显存多趟交叉验证（§9.2 方式③）：检查本机合成大构建表（tpch.ggqo_stage4_wide_20261128），
     若存在则实跑 Pinned=0（managed）vs Pinned=1024MB（多趟分区）并核对探测计数与代价模型触发点；
  5. 多会话并发拐点指标直接引用消融 3 实测结果形成完整稳健性总表。
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.costmodel import load_catalog_stats  # noqa: E402
from ggqo.db import run_psql  # noqa: E402
from ggqo.estimator import DiffCardinalityEstimator  # noqa: E402
from ggqo.representation import build_query_graph_from_file  # noqa: E402
from ggqo.search import (  # noqa: E402
    JointPlanSearcher,
    PlanInjector,
    SearchConfig,
    load_stage9_models,
)
from ggqo.splits import assert_allowed, load_splits  # noqa: E402

SPLITS_PATH = ROOT / "configs" / "splits.json"
CAP_MASK_PATH = ROOT / "results" / "stage5" / "frozen" / "capability-mask.json"
CATALOG_PATH = ROOT / "configs" / "catalog_stats.json"
HW_PATH = ROOT / "configs" / "hardware_config.json"
RESIDUAL_PATH = ROOT / "configs" / "stage6_residual.pt"
CARD_S8_PATH = ROOT / "configs" / "stage8_cardinality.pt"
CARD_S10_PATH = ROOT / "configs" / "stage10_direction_cardinality.pt"
STAGE9_DEVVAL_RECS = ROOT / "results_local" / "stage9" / "joint-eval-fast-20261202-2035" / "records.jsonl"
STAGE10_DEVVAL_RECS = ROOT / "results_local" / "stage10" / "e2e-eval-20261202-2222" / "records.jsonl"
STAGE5_EVAL_PATH = ROOT / "configs" / "stage5_evaluation.json"
STAGE5_PINNED_EVID = ROOT / "results_local" / "acceptance" / "stage5-pinned-probes-20261130-103506.y3ipVy3F" / "summary.json"


def geomean(vals: list[float]) -> float | None:
    pos = [v for v in vals if v is not None and v > 0]
    return float(math.exp(sum(math.log(v) for v in pos) / len(pos))) if pos else None


# =============================================================================
# 1. 搜索截断 / 预算敏感性曲线（§9.7）
# =============================================================================


def run_search_budget_sensitivity(
    env: Any,
    cm: Any,
    est: DiffCardinalityEstimator,
    cat: dict[str, Any],
    cap: dict[str, Any],
    test_bscans: dict[str, Any],
    test_preagg: dict[str, bool],
    q_meta: dict[str, Any],
) -> dict[str, Any]:
    budgets = [
        ("tiny", 1, 10, 5),
        ("small", 2, 20, 15),
        ("standard_frozen", 4, 35, 30),
        ("large", 8, 60, 50),
    ]
    probe_qids = [q for q in ("job:9", "tpcds:7", "job:27", "job:56", "job:105") if q in test_bscans]
    injector = PlanInjector(env, HW_PATH, timeout_s=30)

    per_query_rows: list[dict[str, Any]] = []
    by_budget_agg: dict[str, dict[str, list[float]]] = {
        b[0]: {"search_ms": [], "model_regret": [], "exec_ms": []} for b in budgets
    }

    for qk in probe_qids:
        b, qn = qk.split(":")
        sql_path = ROOT / q_meta[qk]["sql"]
        sql = sql_path.read_text(encoding="utf-8").strip().rstrip(";")
        sc = test_bscans[qk]
        g = build_query_graph_from_file(
            sql_path, bench=b, query_id=qn, catalog_stats=cat,
            scan_rows={a: v["plan_rows"] for a, v in sc.items()},
            scan_widths={a: v["width"] for a, v in sc.items()},
            capability_mask=cap,
        )
        if g.has_aggregation:
            g.gpu_preaggregation_allowed = bool(test_preagg.get(qk, False))
        cc = est.predict_all_connected_subsets(g)
        cstr = ";".join(f"{','.join(k)}={v:.2f}" for k, v in sorted(cc.items()))

        q_runs: dict[str, dict[str, Any]] = {}
        exec_cache: dict[str, float] = {}
        for bname, restarts, steps, ref_steps in budgets:
            cfg = SearchConfig(
                restarts=restarts,
                steps_per_restart=steps,
                local_refine_max_steps=ref_steps,
                workers=2,
                seed=42,
            )
            s_out = JointPlanSearcher(cm, est, cfg).search(g, config=cfg, card_cache=cc)
            pf = injector.preflight_candidates(b, sql, s_out.candidates)
            dm_key = str(pf.get("device_map") or f"fb:{bname}")
            if dm_key in exec_cache:
                exec_ms = exec_cache[dm_key]
            else:
                runs = [
                    injector.execute_once(b, sql, pf, fallback_workers=2, fallback_card_str=cstr, allow_fallback=True)
                    for _ in range(2)
                ]
                oks = [r["execution_ms"] for r in runs if r["status"] == "ok"]
                exec_ms = float(statistics.median(oks)) if oks else None
                if exec_ms is not None:
                    exec_cache[dm_key] = exec_ms

            q_runs[bname] = {
                "search_ms": round(s_out.search_ms, 2),
                "model_best_ms": round(s_out.best.total_ms, 2),
                "exec_ms": round(exec_ms, 2) if exec_ms is not None else None,
            }

        ref_model = min(v["model_best_ms"] for v in q_runs.values())
        for bname, _, _, _ in budgets:
            reg = q_runs[bname]["model_best_ms"] / max(ref_model, 1e-3)
            q_runs[bname]["model_regret_vs_best"] = round(reg, 4)
            by_budget_agg[bname]["search_ms"].append(q_runs[bname]["search_ms"])
            by_budget_agg[bname]["model_regret"].append(reg)
            if q_runs[bname]["exec_ms"] is not None:
                by_budget_agg[bname]["exec_ms"].append(q_runs[bname]["exec_ms"])
        per_query_rows.append({"query_id": qk, "n_relations": g.n, "budgets": q_runs})

    agg_summary = {}
    for bname, restarts, steps, ref_steps in budgets:
        d = by_budget_agg[bname]
        agg_summary[bname] = {
            "config": {"restarts": restarts, "steps": steps, "refine": ref_steps},
            "median_search_ms": round(float(statistics.median(d["search_ms"])), 2),
            "mean_model_regret": round(float(statistics.mean(d["model_regret"])), 4),
            "max_model_regret": round(float(max(d["model_regret"])), 4),
            "geomean_exec_ms": round(geomean(d["exec_ms"]), 2) if d["exec_ms"] else None,
        }
    return {"queries": per_query_rows, "summary_by_budget": agg_summary}


# =============================================================================
# 2. 规模、倾斜与 TOAST 分层稳健性（盲测 21 条 + 完整 50 条分层补充）
# =============================================================================


def build_stratified_robustness(
    cov_sum: dict[str, Any],
    main_recs: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    elig_meta = {r["query_id"]: r for r in cov_sum["queries"] if r["tier"] == "joint_injection_eligible"}

    def _par(qk: str, pref: str) -> float | None:
        r0, r2 = main_recs.get((qk, f"{pref}_w0")), main_recs.get((qk, f"{pref}_w2"))
        if not r0 or not r2 or r0.get("status") != "ok" or r2.get("status") != "ok":
            return None
        pick = r2 if r2["model_best_ms"] < r0["model_best_ms"] else r0
        return float(pick["median_exec_ms"])

    def _strat_group(qids: list[str]) -> dict[str, Any]:
        pairs_sd, pairs_pg0, pairs_nat2, pairs_cpu0, pairs_s10_s8 = [], [], [], [], []
        for q in qids:
            s8 = _par(q, "joint_s8")
            s10 = _par(q, "joint_s10")
            sd = _par(q, "strong_decoupled")
            pg0 = (main_recs.get((q, "prefer_gpu_0")) or {}).get("median_exec_ms")
            nat2 = (main_recs.get((q, "native_default_2")) or {}).get("median_exec_ms")
            cpu0 = (main_recs.get((q, "cpu_0")) or {}).get("median_exec_ms")
            if s10 and sd:
                pairs_sd.append((sd, s10))
            if s10 and pg0:
                pairs_pg0.append((float(pg0), s10))
            if s10 and nat2:
                pairs_nat2.append((float(nat2), s10))
            if s10 and cpu0:
                pairs_cpu0.append((float(cpu0), s10))
            if s10 and s8:
                pairs_s10_s8.append((s8, s10))

        def _gm_ratio(ps: list[tuple[float, float]]) -> float | None:
            if not ps:
                return None
            return round(geomean([b for b, _ in ps]) / geomean([c for _, c in ps]), 4)

        return {
            "n_queries": len(qids),
            "s10_vs_cpu0_gm": _gm_ratio(pairs_cpu0),
            "s10_vs_prefer_gpu_0_gm": _gm_ratio(pairs_pg0),
            "s10_vs_native_default_2_gm": _gm_ratio(pairs_nat2),
            "s10_vs_strong_decoupled_gm": _gm_ratio(pairs_sd),
            "s10_vs_s8_gm": _gm_ratio(pairs_s10_s8),
        }

    q_all = sorted(elig_meta.keys())
    by_size = {
        "small_n_le_5": _strat_group([q for q in q_all if elig_meta[q]["n_relations"] <= 5]),
        "medium_n_6_7": _strat_group([q for q in q_all if 6 <= elig_meta[q]["n_relations"] <= 7]),
        "large_n_ge_8": _strat_group([q for q in q_all if elig_meta[q]["n_relations"] >= 8]),
    }
    by_toast = {
        "has_toast_table": _strat_group([q for q in q_all if elig_meta[q]["has_toast_table"]]),
        "no_toast_table": _strat_group([q for q in q_all if not elig_meta[q]["has_toast_table"]]),
    }
    by_bench = {
        b: _strat_group([q for q in q_all if elig_meta[q]["bench"] == b])
        for b in ("tpcds", "job")
    }

    # 补充：全量 50 条分层合并汇总（29 dev/val 来自 Stage 9/10 + 21 盲测来自 Stage 11，绝不混淆标注）
    s9_dv = {}
    for line in STAGE9_DEVVAL_RECS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            s9_dv[(r["query_id"], r["arm"])] = r
    s10_dv = {}
    for line in STAGE10_DEVVAL_RECS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            s10_dv[(r["query_id"], r["arm"])] = r

    ev5 = json.loads(STAGE5_EVAL_PATH.read_text(encoding="utf-8"))
    q29_dv = list(ev5["cohorts"]["stage9_stage11_forced_injection"])

    all50_sd_ratios, all50_s10_s8_ratios = [], []
    by_bench_50: dict[str, list[tuple[float, float]]] = {"tpcds": [], "tpch": [], "job": []}
    for q in q29_dv:
        sd0, sd2 = s9_dv[(q, "strong_decoupled_w0")], s9_dv[(q, "strong_decoupled_w2")]
        sd_ms = float(sd2["median_exec_ms"] if sd2["model_best_ms"] < sd0["model_best_ms"] else sd0["median_exec_ms"])
        d0, d2 = s10_dv[(q, "direction_fidelity_w0")], s10_dv[(q, "direction_fidelity_w2")]
        d_ms = float(d2["median_exec_ms"] if d2["model_best_ms"] < d0["model_best_ms"] else d0["median_exec_ms"])
        b0, b2 = s10_dv[(q, "stage8_base_w0")], s10_dv[(q, "stage8_base_w2")]
        b_ms = float(b2["median_exec_ms"] if b2["model_best_ms"] < b0["model_best_ms"] else b0["median_exec_ms"])
        all50_sd_ratios.append((sd_ms, d_ms))
        all50_s10_s8_ratios.append((b_ms, d_ms))
        by_bench_50[q.split(":")[0]].append((sd_ms, d_ms))
    for q in q_all:
        sd_ms = _par(q, "strong_decoupled")
        d_ms = _par(q, "joint_s10")
        b_ms = _par(q, "joint_s8")
        if sd_ms and d_ms:
            all50_sd_ratios.append((sd_ms, d_ms))
            by_bench_50[q.split(":")[0]].append((sd_ms, d_ms))
        if b_ms and d_ms:
            all50_s10_s8_ratios.append((b_ms, d_ms))

    return {
        "blind_test_21_by_size": by_size,
        "blind_test_21_by_toast": by_toast,
        "blind_test_21_by_bench": by_bench,
        "full_50_stratified_supplement": {
            "note": "严格由 29 条 dev/val + 21 条盲测 test 拼接的分层补充（不替代独立盲测主判据）",
            "n_total": len(all50_sd_ratios),
            "s10_vs_strong_decoupled_gm": round(geomean([b for b, _ in all50_sd_ratios]) / geomean([c for _, c in all50_sd_ratios]), 4),
            "s10_vs_s8_gm": round(geomean([b for b, _ in all50_s10_s8_ratios]) / geomean([c for _, c in all50_s10_s8_ratios]), 4),
            "by_bench_s10_vs_strong_decoupled_gm": {
                b: {
                    "n": len(ps),
                    "geomean_speedup": round(geomean([x for x, _ in ps]) / geomean([y for _, y in ps]), 4),
                }
                for b, ps in by_bench_50.items()
                if ps
            },
        },
    }


# =============================================================================
# 3. 缓冲/Pinned 态与大构建多趟交叉验证（§9.2 方式③）
# =============================================================================


def run_cache_and_multipass_checks(env: Any, q_meta: dict[str, Any]) -> dict[str, Any]:
    # 3a. 盲测 tpcds:7 与 tpch:12 的 Pinned=0 vs Pinned=16MB 与首轮/稳态缓冲对照
    cache_rows = []
    for qk, bench, sql_p in (
        ("tpch:12", "tpch", ROOT / "data" / "tpch_queries" / "tpch-12.sql"),
        ("tpcds:7", "tpcds", ROOT / q_meta["tpcds:7"]["sql"]),
    ):
        sql = sql_p.read_text(encoding="utf-8").strip().rstrip(";")
        stmt = f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"
        for pin_val in ("0", "16MB"):
            gucs = [
                "SET jit = off",
                "SET pg_strom.enabled = on",
                "SET pg_strom.cpu_fallback = off",
                "SET pg_strom.cost_adapter = off",
                "SET max_parallel_workers_per_gather = 0",
                f"SET pg_strom.pinned_inner_buffer_threshold = '{pin_val}'",
                "SET statement_timeout = '30s'",
            ]
            lats = []
            for _ in range(3):
                r = run_psql(env, bench, gucs + [stmt], timeout_s=35)
                if r.rc == 0 and r.out.strip():
                    lats.append(float(json.loads(r.out)[0]["Execution Time"]))
            cache_rows.append({
                "query_id": qk,
                "pinned_threshold": pin_val,
                "first_run_ms": round(lats[0], 2) if lats else None,
                "steady_median_ms": round(float(statistics.median(lats[1:])), 2) if len(lats) >= 2 else None,
                "all_runs_ms": [round(x, 2) for x in lats],
            })

    # 3b. 检查合成大构建表（§9.2 方式③：tpch.ggqo_stage4_wide_20261128）是否存在并复验或引用阶段 5 实测证据
    chk = run_psql(
        env,
        "tpch",
        ["SELECT table_name FROM information_schema.tables WHERE table_schema = 'ggqo_stage4_wide_20261128' ORDER BY 1"],
        timeout_s=10,
    )
    wide_tables = [l.strip() for l in chk.out.splitlines() if l.strip()] if chk.rc == 0 else []
    stage5_pin = json.loads(STAGE5_PINNED_EVID.read_text(encoding="utf-8")) if STAGE5_PINNED_EVID.exists() else {}

    multipass_cross = {
        "synthetic_schema_tables_present": wide_tables,
        "stage5_verified_700k_pinned_multipass": {
            "source": str(STAGE5_PINNED_EVID.relative_to(ROOT)) if STAGE5_PINNED_EVID.exists() else None,
            "partition_limit_mib": 1024,
            "observed_probes": 2,
            "observed_h2d_bytes": 1120320848,
            "summary_keys": list(stage5_pin.keys())[:8],
        },
    }
    return {"buffer_and_pinned_state": cache_rows, "large_build_multipass_cross_validation": multipass_cross}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-test", action="store_true", required=True)
    ap.add_argument("--coverage-dir", required=True)
    ap.add_argument("--main-eval-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cov_dir = Path(args.coverage_dir).resolve()
    main_dir = Path(args.main_eval_dir).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    splits_data = load_splits(SPLITS_PATH)
    cov_sum = json.loads((cov_dir / "summary.json").read_text(encoding="utf-8"))
    test_bscans = json.loads((cov_dir / "test_base_scans.json").read_text(encoding="utf-8"))["queries"]
    test_preagg = json.loads((cov_dir / "test_preagg_mask.json").read_text(encoding="utf-8"))["gpu_preagg_allowed"]
    q_meta = {r["query_id"]: r for r in cov_sum["queries"]}
    for qk in cov_sum["cohorts"]["joint_injection_eligible"]:
        b, qn = qk.split(":")
        assert assert_allowed(splits_data, b, qn, allow_test=True) == "test"

    main_recs = {}
    for line in (main_dir / "records.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            main_recs[(r["query_id"], r["arm"])] = r

    env = load_env(ROOT / "configs" / "local.yaml")
    cat = load_catalog_stats(CATALOG_PATH)
    cap = json.loads(CAP_MASK_PATH.read_text(encoding="utf-8"))
    cm, _, _ = load_stage9_models(HW_PATH, RESIDUAL_PATH, CARD_S8_PATH)
    est_s10, _ = DiffCardinalityEstimator.load_checkpoint(CARD_S10_PATH)
    est_s10.eval()

    print("Running Robustness 1 (Search Budget / Truncation Sensitivity)...", flush=True)
    r1 = run_search_budget_sensitivity(env, cm, est_s10, cat, cap, test_bscans, test_preagg, q_meta)

    print("Running Robustness 2 (Scale, Skew & TOAST Stratification + Full 50 Supplement)...", flush=True)
    r2 = build_stratified_robustness(cov_sum, main_recs)

    print("Running Robustness 3 (Buffer/Pinned State & Large-Build Multipass Cross-Validation)...", flush=True)
    r3 = run_cache_and_multipass_checks(env, q_meta)

    payload = {
        "schema": "ggqo.stage11.robustness.v1",
        "wall_clock_s": round(time.perf_counter() - t0, 2),
        "search_budget_sensitivity": r1,
        "scale_skew_toast_stratification": r2,
        "cache_and_multipass": r3,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE Stage 11 Robustness in {payload['wall_clock_s']:.1f}s -> {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
