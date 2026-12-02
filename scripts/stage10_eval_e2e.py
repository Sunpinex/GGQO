#!/usr/bin/env python3
"""阶段 10 步骤 10.4：固定阶段 9 联合搜索器下的四类训练目标 29 条查询端到端实机评测。

严格公平规则（对应《实验设计》§9.3–§9.6、§11.3 阶段 10）：
1. 严格冻结阶段 6 代价模型（configs/stage6_residual.pt）、阶段 9 联合搜索器与预算
   （restarts=4, steps_per_restart=35, local_refine_max_steps=30, seed=42）、
   阶段 7 并行度规则（theta*=0.00）及宿主注入契约，仅替换 DiffCardinalityEstimator 权重；
2. 评测 5 组估计器：
   - stage8_base        : 阶段 8 冻结基线权重（configs/stage8_cardinality.pt）
   - q_error            : 阶段 10 同预算点误差目标
   - cost_value         : 阶段 10 同预算成本值型目标（Flow-Loss 式）
   - naive_decision     : 阶段 10 同预算朴素反传决策目标（SPO/soft-argmin 式）
   - direction_fidelity : 阶段 10 同预算方向保真目标（§7.2–§7.3）
3. 在 29 条锁定强制注入查询（19 dev + 10 独立未见 val，零接触 43 条 test）上按 3 轮随机交错
   实测各臂（每轮内对完全相同的 (workers, device_map) 去重复用同轮实测，确保无伪噪声）；
4. 独立报告 dev / 独立 val / 全集及三套基准的几何均值、中位数、总耗时、0 回退率、配对 Wilcoxon
   符号秩检验与 Cliff's δ，并自动并列对照阶段 9 强解耦、阶段 8 同估计器原生规划器与阶段 7 原生基线。
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.costmodel import load_catalog_stats  # noqa: E402
from ggqo.direction import assert_no_test_split  # noqa: E402
from ggqo.estimator import DiffCardinalityEstimator  # noqa: E402
from ggqo.representation import build_query_graph_from_file  # noqa: E402
from ggqo.search import (  # noqa: E402
    JointPlanSearcher,
    PlanInjector,
    SearchConfig,
    load_stage9_models,
)

EVAL_PATH = ROOT / "configs" / "stage5_evaluation.json"
CAP_MASK_PATH = ROOT / "results" / "stage5" / "frozen" / "capability-mask.json"
CATALOG_PATH = ROOT / "configs" / "catalog_stats.json"
HW_PATH = ROOT / "configs" / "hardware_config.json"
RESIDUAL_PATH = ROOT / "configs" / "stage6_residual.pt"
CARD_PATH = ROOT / "configs" / "stage8_cardinality.pt"
BASE_SCANS_PATH = ROOT / "configs" / "stage8_base_scans.json"
CPU_REF_PATH = ROOT / "results" / "stage5" / "frozen" / "cpu-reference.jsonl"

STAGE9_RECORDS_DEFAULT = ROOT / "results_local" / "stage9" / "joint-eval-fast-20261202-2035" / "records.jsonl"
STAGE8_RECORDS_DEFAULT = ROOT / "results_local" / "stage8" / "native-card-control-v2-20261201-2055" / "records.jsonl"
STAGE7_RECORDS_DEFAULT = ROOT / "results_local" / "stage7" / "native-competition-20261201-1635" / "records.jsonl"

MODEL_NAMES = ("stage8_base", "q_error", "cost_value", "naive_decision", "direction_fidelity")


def geomean(vals: list[float]) -> float | None:
    pos = [v for v in vals if v is not None and v > 0]
    if not pos:
        return None
    return float(math.exp(sum(math.log(v) for v in pos) / len(pos)))


def cliffs_delta(base_vals: list[float], cand_vals: list[float]) -> float:
    """Cliff's δ：>0 表示 cand 趋向比 base 更小（更快）。"""
    gt = 0
    lt = 0
    for b in base_vals:
        for c in cand_vals:
            if c < b:
                gt += 1
            elif c > b:
                lt += 1
    denom = max(1, len(base_vals) * len(cand_vals))
    return float((gt - lt) / denom)


def _load_cpu_refs() -> tuple[dict[str, tuple[int, int]], dict[str, float]]:
    digests: dict[str, tuple[int, int]] = {}
    exec_ms: dict[str, float] = {}
    for line in CPU_REF_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        qk = f"{r['query']['bench']}:{int(r['query']['id'])}"
        digests[qk] = (int(r["result"]["n"]), int(r["result"]["hash"]))
        exec_ms[qk] = float(r["timing"]["execution_ms"])
    return digests, exec_ms


def _load_external_arm_ms(path: Path) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        qk, arm = r.get("query_id"), r.get("arm")
        if not qk or not arm:
            continue
        if r.get("status") == "ok" and r.get("digest_match", True):
            ms = r.get("median_exec_ms") or r.get("execution_ms") or r.get("median_ms")
            if ms is not None and float(ms) > 0:
                out[(qk, arm)] = float(ms)
    return out


def _load_stage9_par_ms(path: Path) -> dict[str, float]:
    by_qa: dict[tuple[str, str], dict[str, Any]] = {}
    if not path.exists():
        return {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            by_qa[(r["query_id"], r["arm"])] = r
    out: dict[str, float] = {}
    for q in {k[0] for k in by_qa}:
        s0 = by_qa.get((q, "strong_decoupled_w0"))
        s2 = by_qa.get((q, "strong_decoupled_w2"))
        if s0 and s2 and s0.get("status") == "ok" and s2.get("status") == "ok":
            pick = s2 if s2["model_best_ms"] < s0["model_best_ms"] else s0
            out[q] = float(pick["median_exec_ms"])
    return out


def compare_paired_arms(
    qids: list[str],
    base_map: dict[str, float],
    cand_map: dict[str, float],
) -> dict[str, Any]:
    paired = [q for q in qids if q in base_map and q in cand_map and base_map[q] > 0 and cand_map[q] > 0]
    if not paired:
        return {"n_paired": 0}
    b_vals = [base_map[q] for q in paired]
    c_vals = [cand_map[q] for q in paired]
    gb = geomean(b_vals)
    gc = geomean(c_vals)
    ratios = [b / c for b, c in zip(b_vals, c_vals)]
    rel_drops = [(b - c) / b for b, c in zip(b_vals, c_vals)]
    log_diffs = [math.log(b) - math.log(c) for b, c in zip(b_vals, c_vals)]  # >0 means cand faster
    nonzero = [d for d in log_diffs if abs(d) > 1e-4]

    p_two = None
    p_one_faster = None
    if len(nonzero) >= 5:
        try:
            p_two = float(wilcoxon(nonzero, alternative="two-sided").pvalue)
            p_one_faster = float(wilcoxon(nonzero, alternative="greater").pvalue)
        except Exception:
            pass

    wins = sum(1 for r in ratios if r > 1.05)
    losses = sum(1 for r in ratios if r < (1.0 / 1.05))
    ties = len(paired) - wins - losses
    return {
        "n_paired": len(paired),
        "base_geomean_ms": round(gb, 3) if gb else None,
        "cand_geomean_ms": round(gc, 3) if gc else None,
        "geomean_speedup": round(gb / gc, 4) if (gb and gc) else None,
        "total_base_ms": round(sum(b_vals), 2),
        "total_cand_ms": round(sum(c_vals), 2),
        "total_speedup": round(sum(b_vals) / sum(c_vals), 4),
        "median_rel_drop_pct": round(100.0 * float(statistics.median(rel_drops)), 2),
        "cliffs_delta": round(cliffs_delta(b_vals, c_vals), 4),
        "wilcoxon_p_two_sided": round(p_two, 5) if p_two is not None else None,
        "wilcoxon_p_one_sided_faster": round(p_one_faster, 5) if p_one_faster is not None else None,
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def _arm_stats(qids: list[str], arm_recs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ok = [arm_recs[q] for q in qids if q in arm_recs and arm_recs[q].get("status") == "ok"]
    ms_list = [float(r["median_exec_ms"]) for r in ok if r.get("median_exec_ms") is not None]
    s_ms = sorted(ms_list)
    return {
        "n_total": len(qids),
        "n_ok": len(ok),
        "n_digest_ok": sum(1 for r in ok if r.get("digest_match", False)),
        "n_fallbacks": sum(1 for r in ok if r.get("fallback_used", False)),
        "geomean_exec_ms": round(geomean(ms_list), 3) if ms_list else None,
        "median_exec_ms": round(float(statistics.median(ms_list)), 3) if ms_list else None,
        "p90_exec_ms": round(float(s_ms[int(0.9 * (len(s_ms) - 1))]), 3) if s_ms else None,
        "total_exec_ms": round(sum(ms_list), 2) if ms_list else None,
        "median_search_ms": round(float(statistics.median(r["search_ms"] for r in ok if "search_ms" in r)), 2) if ok else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", required=True, help="Output directory from stage10_train_compare.py")
    ap.add_argument("--out", required=True, help="Output directory under results_local/stage10/")
    ap.add_argument("--seed-ckpt", type=int, default=42, help="Paired seed checkpoint to evaluate (default: 42)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--timeout-s", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--summarize-only", action="store_true", help="Recompute summary.json from existing records.jsonl in --out")
    args = ap.parse_args()

    train_dir = Path(args.train_dir).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t_wall0 = time.perf_counter()

    env = load_env(ROOT / "configs" / "local.yaml")
    cat = load_catalog_stats(CATALOG_PATH)
    cap = json.loads(CAP_MASK_PATH.read_text(encoding="utf-8"))
    bscan = json.loads(BASE_SCANS_PATH.read_text(encoding="utf-8"))["queries"]
    ev = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    cpu_digests, cpu_ms = _load_cpu_refs()

    q29 = list(ev["cohorts"]["stage9_stage11_forced_injection"])
    assert_no_test_split([ev["queries"][q]["split"] for q in q29], context="stage10_eval_e2e")

    # 严格加载冻结阶段 6 代价模型 + 5 组待比估计器权重
    cm, est_s8, _ = load_stage9_models(HW_PATH, RESIDUAL_PATH, CARD_PATH)
    estimators: dict[str, DiffCardinalityEstimator] = {"stage8_base": est_s8}
    ckpt_paths: dict[str, str] = {"stage8_base": str(CARD_PATH.relative_to(ROOT))}
    for name in ("q_error", "cost_value", "naive_decision", "direction_fidelity"):
        p = train_dir / "checkpoints" / f"{name}_seed{args.seed_ckpt}.pt"
        if not p.exists():
            raise FileNotFoundError(f"Missing Stage 10 checkpoint: {p}")
        est_m, _ = DiffCardinalityEstimator.load_checkpoint(p)
        est_m.eval()
        for param in est_m.parameters():
            param.requires_grad_(False)
        estimators[name] = est_m
        ckpt_paths[name] = str(p.relative_to(ROOT))

    injector = PlanInjector(env, HW_PATH, timeout_s=args.timeout_s)
    rng = random.Random(args.seed)

    arms = [f"{m}_w{w}" for m in MODEL_NAMES for w in (0, 2)]
    records: dict[tuple[str, str], dict[str, Any]] = {}
    rec_path = out_dir / "records.jsonl"
    plans_path = out_dir / "explain_plans.jsonl"

    if args.summarize_only:
        for line in rec_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                records[(r["query_id"], r["arm"])] = r
        assert len(records) == len(q29) * len(arms), f"Incomplete records: {len(records)} vs {len(q29) * len(arms)}"
    else:
        with rec_path.open("w", encoding="utf-8") as rf, plans_path.open("w", encoding="utf-8") as pf:
            for idx, qk in enumerate(q29, 1):
                info = ev["queries"][qk]
                bench, qid = qk.split(":")
                split = info["split"]
                sql = (ROOT / info["sql"]).read_text(encoding="utf-8").strip().rstrip(";")
                sc = bscan[qk]
                g = build_query_graph_from_file(
                    ROOT / info["sql"],
                    bench=bench,
                    query_id=qid,
                    catalog_stats=cat,
                    scan_rows={a: v["plan_rows"] for a, v in sc.items()},
                    scan_widths={a: v["width"] for a, v in sc.items()},
                    capability_mask=cap,
                )

                # 1. 对 5 组估计器分别运行完全冻结的阶段 9 联合搜索器 + 轻预检
                search_outs: dict[str, Any] = {}
                preflights: dict[str, dict[str, Any]] = {}
                card_strs: dict[str, str] = {}

                for m_name in MODEL_NAMES:
                    est_m = estimators[m_name]
                    with torch.no_grad():
                        ccache = est_m.predict_all_connected_subsets(g)
                    card_strs[m_name] = ";".join(f"{','.join(k)}={v:.2f}" for k, v in sorted(ccache.items()))
                    for w in (0, 2):
                        arm = f"{m_name}_w{w}"
                        cfg = SearchConfig(
                            restarts=4,
                            steps_per_restart=35,
                            local_refine_max_steps=30,
                            workers=w,
                            seed=42,
                        )
                        s_out = JointPlanSearcher(cm, est_m, cfg).search(g, config=cfg, card_cache=ccache)
                        search_outs[arm] = s_out
                        preflights[arm] = injector.preflight_candidates(bench, sql, s_out.candidates)

                # 2. 按唯一可执行计划键去重后做 3 轮随机交错实机计时（相同计划共享同轮精确读数，避免伪噪声）
                arm_plan_keys: dict[str, tuple[Any, ...]] = {}
                key_to_rep_arm: dict[tuple[Any, ...], str] = {}
                for arm in arms:
                    m_name = arm.rsplit("_w", 1)[0]
                    w = 2 if arm.endswith("_w2") else 0
                    pf_res = preflights[arm]
                    if pf_res.get("ok") and pf_res.get("device_map"):
                        pkey = ("dm", w, pf_res["device_map"])
                    else:
                        pkey = ("fb", w, m_name)
                    arm_plan_keys[arm] = pkey
                    if pkey not in key_to_rep_arm:
                        key_to_rep_arm[pkey] = arm

                unique_keys = list(key_to_rep_arm.keys())
                key_runs: dict[tuple[Any, ...], list[dict[str, Any]]] = {k: [] for k in unique_keys}
                for _rep in range(args.reps):
                    order = list(unique_keys)
                    rng.shuffle(order)
                    for pkey in order:
                        rep_arm = key_to_rep_arm[pkey]
                        m_name = rep_arm.rsplit("_w", 1)[0]
                        w = 2 if rep_arm.endswith("_w2") else 0
                        ex = injector.execute_once(
                            bench,
                            sql,
                            preflights[rep_arm],
                            fallback_workers=w,
                            fallback_card_str=card_strs[m_name],
                            allow_fallback=True,
                        )
                        key_runs[pkey].append(ex)

                # 3. 按唯一计划核对一次结果摘要并写入全部 10 臂记录
                ref_dig = cpu_digests.get(qk)
                key_digest: dict[tuple[Any, ...], dict[str, Any]] = {}
                for pkey, runs in key_runs.items():
                    ok_runs = [r for r in runs if r["status"] == "ok"]
                    if len(ok_runs) == args.reps:
                        med_ms = float(statistics.median(r["execution_ms"] for r in ok_runs))
                        rep_best = min(ok_runs, key=lambda r: abs(r["execution_ms"] - med_ms))
                        key_digest[pkey] = injector.verify_digest(bench, sql, rep_best["gucs_used"], ref_dig)
                    else:
                        key_digest[pkey] = {"n": None, "hash": None, "digest_match": False}

                for arm in arms:
                    m_name = arm.rsplit("_w", 1)[0]
                    w = 2 if arm.endswith("_w2") else 0
                    s_out = search_outs[arm]
                    pf_res = preflights[arm]
                    pkey = arm_plan_keys[arm]
                    runs = key_runs[pkey]
                    ok_runs = [r for r in runs if r["status"] == "ok"]
                    dig = key_digest[pkey]

                    if len(ok_runs) == args.reps:
                        exec_list = [r["execution_ms"] for r in ok_runs]
                        med_exec = float(statistics.median(exec_list))
                        med_plan = float(statistics.median(r["planning_ms"] for r in ok_runs))
                        rep_best = min(ok_runs, key=lambda r: abs(r["execution_ms"] - med_exec))
                        status = "ok"
                        fb_used = any(r["fallback_used"] for r in ok_runs)
                        explain_doc = rep_best["explain_doc"]
                        plan_sha = rep_best["plan_sha256"]
                        gpu_used = bool(rep_best["gpu_used"])
                    else:
                        exec_list = [r.get("execution_ms") for r in runs]
                        med_exec = None
                        med_plan = None
                        status = "error"
                        fb_used = any(r.get("fallback_used", False) for r in runs)
                        explain_doc = None
                        plan_sha = None
                        gpu_used = False

                    rec = {
                        "query_id": qk,
                        "bench": bench,
                        "split": split,
                        "model": m_name,
                        "arm": arm,
                        "workers_target": w,
                        "status": status,
                        "digest_match": bool(dig.get("digest_match", False)),
                        "fallback_used": fb_used,
                        "gpu_used": gpu_used,
                        "model_best_ms": round(float(s_out.best.total_ms), 3),
                        "search_ms": round(float(s_out.search_ms), 2),
                        "preflight_ok": bool(pf_res.get("ok", False)),
                        "median_exec_ms": round(med_exec, 3) if med_exec is not None else None,
                        "median_plan_ms": round(med_plan, 3) if med_plan is not None else None,
                        "exec_runs_ms": [round(x, 3) if x is not None else None for x in exec_list],
                        "plan_sha256": plan_sha,
                        "unique_plans_in_query": len(unique_keys),
                    }
                    records[(qk, arm)] = rec
                    rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if explain_doc is not None:
                        pf.write(json.dumps({"query_id": qk, "arm": arm, "plan": explain_doc}, ensure_ascii=False) + "\n")
                rf.flush()
                pf.flush()

                # 简明单行进度输出（对比 stage8_base vs q_error vs direction_fidelity）
                def _pm(m: str) -> float:
                    r0, r2 = records[(qk, f"{m}_w0")], records[(qk, f"{m}_w2")]
                    pick = r2 if (r2["model_best_ms"] < r0["model_best_ms"]) else r0
                    return float(pick["median_exec_ms"] or -1.0)

                print(
                    f"[{idx:2d}/{len(q29)}] {qk:9s} [{split:3s}] uniq={len(unique_keys):2d} | "
                    f"s8={_pm('stage8_base'):7.1f}  qerr={_pm('q_error'):7.1f}  "
                    f"cval={_pm('cost_value'):7.1f}  ndec={_pm('naive_decision'):7.1f}  "
                    f"dir={_pm('direction_fidelity'):7.1f}",
                    flush=True,
                )

    # 派生各模型的 par 臂（严格沿用阶段 7 冻结灰盒规则 theta*=0.00：model_w2 < model_w0 时选 w=2）
    par_recs: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in MODEL_NAMES}
    w0_recs: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in MODEL_NAMES}
    w2_recs: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in MODEL_NAMES}
    for m in MODEL_NAMES:
        for qk in q29:
            r0 = records[(qk, f"{m}_w0")]
            r2 = records[(qk, f"{m}_w2")]
            w0_recs[m][qk] = r0
            w2_recs[m][qk] = r2
            chosen_w = 2 if (r2["model_best_ms"] < r0["model_best_ms"]) else 0
            chosen = r2 if chosen_w == 2 else r0
            par_recs[m][qk] = {**chosen, "chosen_workers": chosen_w}

    # 加载外部冻结基线用于全景对照
    s9_sd_par = _load_stage9_par_ms(STAGE9_RECORDS_DEFAULT)
    s8_ext = _load_external_arm_ms(STAGE8_RECORDS_DEFAULT)
    s7_ext = _load_external_arm_ms(STAGE7_RECORDS_DEFAULT)
    ext_maps = {
        "cpu_ref": cpu_ms,
        "strong_decoupled_par": s9_sd_par,
        "stage7_prefer_gpu_0": {q: v for (q, a), v in s7_ext.items() if a == "prefer_gpu_0"},
        "stage7_native_default_2": {q: v for (q, a), v in s7_ext.items() if a == "native_default_2"},
        "stage8_model_2_estcard": {q: v for (q, a), v in s8_ext.items() if a == "model_2_estcard"},
    }

    def _ms_map(d: dict[str, dict[str, Any]]) -> dict[str, float]:
        return {q: float(r["median_exec_ms"]) for q, r in d.items() if r.get("status") == "ok" and r.get("median_exec_ms")}

    def _summarize_slice(sub_qids: list[str]) -> dict[str, Any]:
        arms_s = {}
        for m in MODEL_NAMES:
            arms_s[f"{m}_w0"] = _arm_stats(sub_qids, w0_recs[m])
            arms_s[f"{m}_w2"] = _arm_stats(sub_qids, w2_recs[m])
            arms_s[f"{m}_par"] = _arm_stats(sub_qids, par_recs[m])

        comps = {}
        dir_par = _ms_map(par_recs["direction_fidelity"])
        dir_w0 = _ms_map(w0_recs["direction_fidelity"])
        dir_w2 = _ms_map(w2_recs["direction_fidelity"])
        for base_m in ("stage8_base", "q_error", "cost_value", "naive_decision"):
            comps[f"dir_par_vs_{base_m}_par"] = compare_paired_arms(sub_qids, _ms_map(par_recs[base_m]), dir_par)
            comps[f"dir_w0_vs_{base_m}_w0"] = compare_paired_arms(sub_qids, _ms_map(w0_recs[base_m]), dir_w0)
            comps[f"dir_w2_vs_{base_m}_w2"] = compare_paired_arms(sub_qids, _ms_map(w2_recs[base_m]), dir_w2)
        for ename, emap in ext_maps.items():
            comps[f"dir_par_vs_{ename}"] = compare_paired_arms(sub_qids, emap, dir_par)
        return {"n_queries": len(sub_qids), "arms": arms_s, "comparisons": comps}

    dev_qids = [q for q in q29 if ev["queries"][q]["split"] == "dev"]
    val_qids = [q for q in q29 if ev["queries"][q]["split"] == "val"]
    by_bench = {
        b: _summarize_slice([q for q in q29 if q.startswith(f"{b}:")])
        for b in ("tpcds", "tpch", "job")
    }

    summary = {
        "schema": "ggqo.stage10.e2e-eval.v1",
        "checkpoints": ckpt_paths,
        "wall_clock_s": round(time.perf_counter() - t_wall0, 2),
        "reps": args.reps,
        "timeout_s": args.timeout_s,
        "test_queries_touched": 0,
        "splits": {
            "all": _summarize_slice(q29),
            "dev": _summarize_slice(dev_qids),
            "val": _summarize_slice(val_qids),
        },
        "by_bench": by_bench,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Stage 10 End-to-End Summary (Frozen Stage 9 Joint Searcher, 29 Queries) ===")
    for sp_name in ("all", "dev", "val"):
        sp = summary["splits"][sp_name]
        print(f"\n[{sp_name.upper()} n={sp['n_queries']}] par geomean (ms) / total (ms):")
        for m in MODEL_NAMES:
            a = sp["arms"][f"{m}_par"]
            print(f"  {m:20s}: ok={a['n_ok']}/{a['n_total']} fb={a['n_fallbacks']} geomean={a['geomean_exec_ms']:7.2f}ms med={a['median_exec_ms']:7.2f}ms total={a['total_exec_ms']:8.1f}ms")
        print(f"  Key comparisons (direction_fidelity_par):")
        for ck in ("dir_par_vs_stage8_base_par", "dir_par_vs_q_error_par", "dir_par_vs_cost_value_par", "dir_par_vs_naive_decision_par", "dir_par_vs_strong_decoupled_par", "dir_par_vs_stage8_model_2_estcard"):
            c = sp["comparisons"][ck]
            print(f"    {ck:36s}: gm={c.get('geomean_speedup')}x tot={c.get('total_speedup')}x W/L/T={c.get('wins')}/{c.get('losses')}/{c.get('ties')} p_1s={c.get('wilcoxon_p_one_sided_faster')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
