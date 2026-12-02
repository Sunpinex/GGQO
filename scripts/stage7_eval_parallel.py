#!/usr/bin/env python3
"""阶段 7 步骤 7.3：§4.9 并行度收益阈值决策（dev 标定、val 独立验证）与维度归因、上下文可见性分析。"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.costmodel import GreyBoxHeteroCostModel, extract_plan_ir, load_catalog_stats  # noqa: E402

HW_CONFIG_PATH = ROOT / "configs" / "hardware_config.json"
CATALOG_STATS_PATH = ROOT / "configs" / "catalog_stats.json"
RESIDUAL_CKPT_PATH = ROOT / "configs" / "stage6_residual.pt"
CPU_REF_PATH = ROOT / "results" / "stage5" / "frozen" / "cpu-reference.jsonl"


def geomean(xs: list[float]) -> float | None:
    vals = [x for x in xs if x > 0 and math.isfinite(x)]
    if not vals:
        return None
    return math.exp(sum(math.log(x) for x in vals) / len(vals))


def load_models() -> tuple[GreyBoxHeteroCostModel, GreyBoxHeteroCostModel]:
    wb = GreyBoxHeteroCostModel(hw_cfg=HW_CONFIG_PATH, use_residual=False)
    wb.eval()

    gb = GreyBoxHeteroCostModel(hw_cfg=HW_CONFIG_PATH, use_residual=True)
    ckpt = torch.load(RESIDUAL_CKPT_PATH, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        gb.load_state_dict(ckpt["state_dict"], strict=True)
    else:
        gb.load_state_dict(ckpt, strict=True)
    gb.eval()
    return wb, gb


def score_plan(
    model: GreyBoxHeteroCostModel,
    plan: dict[str, Any],
    catalog_stats: dict[str, Any],
    *,
    db: str,
) -> float:
    ir = extract_plan_ir(plan, bench=db, card_source="plan", catalog_stats=catalog_stats)
    with torch.no_grad():
        res = model.evaluate_hard(ir)
    return float(res["total_ms"].item())


def evaluate_theta(
    rows: list[dict[str, Any]],
    theta: float,
    *,
    gain_key: str,
) -> dict[str, Any]:
    chosen_ms = []
    m0_ms = []
    m2_ms = []
    n_par_picked = 0
    n_launched_gt0 = 0
    reg_gt5_vs_m0 = 0
    reg_gt10_vs_m0 = 0
    dir_correct = 0
    dir_total = 0
    reg_queries = []

    for r in rows:
        g = r[gain_key]
        pick_par = (r["m2_workers_planned"] > 0) and (g >= theta)
        ms0 = r["m0_ms"]
        ms2 = r["m2_ms"]
        c_ms = ms2 if pick_par else ms0
        chosen_ms.append(c_ms)
        m0_ms.append(ms0)
        m2_ms.append(ms2)
        if pick_par:
            n_par_picked += 1
            if r["m2_workers_launched"] > 0:
                n_launched_gt0 += 1
            if ms2 > ms0 * 1.05:
                reg_gt5_vs_m0 += 1
                reg_queries.append(
                    {
                        "query_id": r["query_id"],
                        "m0_ms": ms0,
                        "m2_ms": ms2,
                        "ratio": round(ms2 / max(ms0, 1e-6), 4),
                        "pred_gain": round(g, 4),
                    }
                )
            if ms2 > ms0 * 1.10:
                reg_gt10_vs_m0 += 1
        # Direction accuracy on queries where m2 actually plans parallel workers
        if r["m2_workers_planned"] > 0:
            dir_total += 1
            actual_par_faster = ms2 < ms0
            if pick_par == actual_par_faster:
                dir_correct += 1

    sp_vs_m0 = [a / max(b, 1e-6) for a, b in zip(m0_ms, chosen_ms)]
    sp_vs_m2 = [a / max(b, 1e-6) for a, b in zip(m2_ms, chosen_ms)]
    tot_m0 = sum(m0_ms)
    tot_chosen = sum(chosen_ms)
    tot_m2 = sum(m2_ms)
    return {
        "theta": round(theta, 4),
        "n_queries": len(rows),
        "n_picked_parallel": n_par_picked,
        "n_launched_parallel": n_launched_gt0,
        "total_ms_chosen": round(tot_chosen, 2),
        "total_ms_model_0": round(tot_m0, 2),
        "total_ms_model_2": round(tot_m2, 2),
        "total_reduction_vs_model_0_pct": round((1.0 - tot_chosen / max(tot_m0, 1e-6)) * 100.0, 2),
        "geomean_ms_chosen": round(geomean(chosen_ms), 2) if chosen_ms else None,
        "geomean_speedup_vs_model_0": round(geomean(sp_vs_m0), 4) if sp_vs_m0 else None,
        "geomean_speedup_vs_model_2": round(geomean(sp_vs_m2), 4) if sp_vs_m2 else None,
        "regressions_gt5pct_vs_model_0": reg_gt5_vs_m0,
        "regressions_gt10pct_vs_model_0": reg_gt10_vs_m0,
        "direction_accuracy": round(dir_correct / dir_total, 4) if dir_total else None,
        "direction_eligible": dir_total,
        "regressed_queries": reg_queries,
    }


def calibrate_theta_dev(
    dev_rows: list[dict[str, Any]],
    *,
    gain_key: str,
) -> tuple[float, list[dict[str, Any]]]:
    """Calibrate theta strictly on dev split.

    Grid includes 0.00..0.50 step 0.01 plus -0.05. Selection criterion:
    maximize geomean_speedup_vs_model_0 on dev while penalizing >5% regressions
    via explicit Pareto selection: first look for theta minimizing geomean_ms_chosen
    subject to regressions_gt5pct_vs_model_0 <= min_reg_at_positive_gain;
    specifically choose theta minimizing (geomean_ms_chosen * (1 + 0.02 * reg_gt5)),
    breaking ties by smaller total_ms_chosen then larger theta (more conservative).
    """
    grid = [-0.05] + [round(i * 0.01, 2) for i in range(0, 51)] + [1.01]
    curve = [evaluate_theta(dev_rows, th, gain_key=gain_key) for th in grid]

    # Also compute unconstrained best geomean on dev vs regression-guarded best
    def obj(item: dict[str, Any]) -> tuple[float, float, float]:
        gm = item["geomean_ms_chosen"] or 1e12
        # Mild 1.5% geometric-mean penalty per >5% regression aligns with §4.9 zero/low-regression goal
        penalized = gm * (1.0 + 0.015 * item["regressions_gt5pct_vs_model_0"])
        return (round(penalized, 4), item["total_ms_chosen"], -item["theta"])

    best = min(curve, key=obj)
    return float(best["theta"]), curve


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--native-dir", required=True, help="Output directory from stage7_eval_native.py")
    ap.add_argument("--out", required=True, help="Output directory for Step 7.3 parallel & attribution report")
    args = ap.parse_args()

    native_dir = Path(args.native_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    catalog_stats = load_catalog_stats(CATALOG_STATS_PATH)
    wb_model, gb_model = load_models()

    # Load records and plans
    records: dict[tuple[str, str], dict[str, Any]] = {}
    with (native_dir / "records.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                records[(r["query_id"], r["arm"])] = r

    plans: dict[tuple[str, str], dict[str, Any]] = {}
    with (native_dir / "explain_plans.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                p = json.loads(line)
                plans[(p["query_id"], p["arm"])] = p["plan"]

    cpu_ref = {}
    with CPU_REF_PATH.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                cpu_ref[f"{r['query']['bench']}:{r['query']['id']}"] = float(r["timing"]["execution_ms"])

    qids = sorted({q for q, _ in records.keys()})
    has_par_arm = any(a == "model_2_par" for _, a in records.keys())
    par_arms = [("model_2", "model_2")]
    if has_par_arm:
        par_arms.append(("model_2_par", "model_2_par"))

    rows_by_pair: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in par_arms}
    ctx_vis_rows = []
    for q in qids:
        r0 = records[(q, "model_0")]
        rnd0 = records[(q, "native_default_0")]
        rpg0 = records[(q, "prefer_gpu_0")]
        rnd2 = records[(q, "native_default_2")]
        db = r0["bench"]

        if (q, "model_0") not in plans or r0["status"] == "exec_error":
            continue
        p0 = plans[(q, "model_0")]
        pnd0 = plans[(q, "native_default_0")]
        ppg0 = plans[(q, "prefer_gpu_0")]

        gb_p0 = score_plan(gb_model, p0, catalog_stats, db=db)
        wb_p0 = score_plan(wb_model, p0, catalog_stats, db=db)

        m0_ms = float(r0["execution_ms"]) if r0.get("execution_ms") is not None else 30000.0
        nd0_ms = float(rnd0["execution_ms"]) if rnd0.get("execution_ms") is not None else 30000.0
        pg0_ms = float(rpg0["execution_ms"]) if rpg0.get("execution_ms") is not None else 30000.0
        nd2_ms = float(rnd2["execution_ms"]) if rnd2.get("execution_ms") is not None else 30000.0

        for pair_name, par_arm in par_arms:
            r2 = records[(q, par_arm)]
            if (q, par_arm) not in plans or r2["status"] == "exec_error":
                continue
            p2 = plans[(q, par_arm)]
            gb_p2 = score_plan(gb_model, p2, catalog_stats, db=db)
            wb_p2 = score_plan(wb_model, p2, catalog_stats, db=db)
            gb_gain = 1.0 - gb_p2 / max(gb_p0, 1e-6)
            wb_gain = 1.0 - wb_p2 / max(wb_p0, 1e-6)
            m2_ms = float(r2["execution_ms"]) if r2.get("execution_ms") is not None else 30000.0
            rows_by_pair[pair_name].append(
                {
                    "query_id": q,
                    "bench": db,
                    "split": r0["split"],
                    "cpu0_ms": cpu_ref[q],
                    "nd0_ms": nd0_ms,
                    "pg0_ms": pg0_ms,
                    "nd2_ms": nd2_ms,
                    "m0_ms": m0_ms,
                    "m2_ms": m2_ms,
                    "m0_status": r0["status"],
                    "m2_status": r2["status"],
                    "m0_gpu_nodes": r0["explain_sig"]["gpu_nodes"],
                    "m2_gpu_nodes": r2["explain_sig"]["gpu_nodes"],
                    "m2_workers_planned": r2["explain_sig"]["workers_planned"],
                    "m2_workers_launched": r2.get("workers_launched", 0),
                    "gb_pred_0_ms": round(gb_p0, 3),
                    "gb_pred_2_ms": round(gb_p2, 3),
                    "gb_gain": round(gb_gain, 5),
                    "wb_pred_0_ms": round(wb_p0, 3),
                    "wb_pred_2_ms": round(wb_p2, 3),
                    "wb_gain": round(wb_gain, 5),
                    "actual_gain": round(1.0 - m2_ms / max(m0_ms, 1e-6), 5),
                }
            )

        # Context-visibility comparison on serial candidate pool {model_0, native_default_0, prefer_gpu_0}
        # Put model_0 first so exact plan/score ties keep host model_0 without artificial tie-break flips
        if rnd0["status"] != "exec_error" and rpg0["status"] != "exec_error":
            pool = [
                ("model_0", p0, m0_ms, r0["explain_sig"]["plan_sha256"]),
                ("native_default_0", pnd0, nd0_ms, rnd0["explain_sig"]["plan_sha256"]),
                ("prefer_gpu_0", ppg0, pg0_ms, rpg0["explain_sig"]["plan_sha256"]),
            ]
            gb_scores = [(name, score_plan(gb_model, pl, catalog_stats, db=db), ms, sha) for name, pl, ms, sha in pool]
            wb_scores = [(name, score_plan(wb_model, pl, catalog_stats, db=db), ms, sha) for name, pl, ms, sha in pool]
            gb_pick = min(gb_scores, key=lambda x: round(x[1], 6))
            wb_pick = min(wb_scores, key=lambda x: round(x[1], 6))
            oracle_pick = min(pool, key=lambda x: x[2])
            ctx_vis_rows.append(
                {
                    "query_id": q,
                    "split": r0["split"],
                    "host_model0_ms": m0_ms,
                    "whole_plan_wb_pick": wb_pick[0],
                    "whole_plan_wb_diff_plan": wb_pick[3] != pool[0][3],
                    "whole_plan_wb_ms": wb_pick[2],
                    "whole_plan_gb_pick": gb_pick[0],
                    "whole_plan_gb_diff_plan": gb_pick[3] != pool[0][3],
                    "whole_plan_gb_ms": gb_pick[2],
                    "oracle_pool_pick": oracle_pick[0],
                    "oracle_pool_ms": oracle_pick[2],
                }
            )

    results_by_pair = {}
    for pair_name, rows in rows_by_pair.items():
        dev_rows = [r for r in rows if r["split"] == "dev"]
        val_rows = [r for r in rows if r["split"] == "val"]
        results_by_scorer = {}
        for label, gkey in [("greybox", "gb_gain"), ("whitebox", "wb_gain")]:
            theta_star, dev_curve = calibrate_theta_dev(dev_rows, gain_key=gkey)
            evals = {}
            for sp_name, sp_rows in [("dev", dev_rows), ("val", val_rows), ("overall", rows)]:
                evals[sp_name] = {
                    "calibrated": evaluate_theta(sp_rows, theta_star, gain_key=gkey),
                    "theta_0_00": evaluate_theta(sp_rows, 0.0, gain_key=gkey),
                    "theta_0_05_doc_example": evaluate_theta(sp_rows, 0.05, gain_key=gkey),
                    "always_w2": evaluate_theta(sp_rows, -10.0, gain_key=gkey),
                    "always_w0": evaluate_theta(sp_rows, 10.0, gain_key=gkey),
                }
                cal_ms = [
                    (r["m2_ms"] if (r["m2_workers_planned"] > 0 and r[gkey] >= theta_star) else r["m0_ms"])
                    for r in sp_rows
                ]
                evals[sp_name]["vs_baselines"] = {
                    "vs_cpu_0": round(geomean([r["cpu0_ms"] / max(c, 1e-6) for r, c in zip(sp_rows, cal_ms)]), 4),
                    "vs_native_default_0": round(geomean([r["nd0_ms"] / max(c, 1e-6) for r, c in zip(sp_rows, cal_ms)]), 4),
                    "vs_prefer_gpu_0": round(geomean([r["pg0_ms"] / max(c, 1e-6) for r, c in zip(sp_rows, cal_ms)]), 4),
                    "vs_native_default_2": round(geomean([r["nd2_ms"] / max(c, 1e-6) for r, c in zip(sp_rows, cal_ms)]), 4),
                    "vs_model_0": round(geomean([r["m0_ms"] / max(c, 1e-6) for r, c in zip(sp_rows, cal_ms)]), 4),
                    "vs_model_2": round(geomean([r["m2_ms"] / max(c, 1e-6) for r, c in zip(sp_rows, cal_ms)]), 4),
                }
            results_by_scorer[label] = {
                "theta_star_dev": theta_star,
                "evaluations": evals,
                "dev_calibration_curve": dev_curve,
            }
        gb_th = results_by_scorer["greybox"]["theta_star_dev"]
        for r in rows:
            pick_par = (r["m2_workers_planned"] > 0) and (r["gb_gain"] >= gb_th)
            r["chosen_arm_greybox"] = pair_name if pick_par else "model_0"
            r["chosen_ms_greybox"] = r["m2_ms"] if pick_par else r["m0_ms"]
            r["chosen_workers_launched_greybox"] = r["m2_workers_launched"] if pick_par else 0
        results_by_pair[pair_name] = {"scorers": results_by_scorer, "per_query": rows}

    # Summarize context-visibility gap
    ctx_summary = {}
    for sp_name in ("dev", "val", "overall"):
        sub = [x for x in ctx_vis_rows if sp_name == "overall" or x["split"] == sp_name]
        ctx_summary[sp_name] = {
            "n_queries": len(sub),
            "host_model0_total_ms": round(sum(x["host_model0_ms"] for x in sub), 2),
            "whole_plan_wb_total_ms": round(sum(x["whole_plan_wb_ms"] for x in sub), 2),
            "whole_plan_gb_total_ms": round(sum(x["whole_plan_gb_ms"] for x in sub), 2),
            "oracle_pool_total_ms": round(sum(x["oracle_pool_ms"] for x in sub), 2),
            "host_model0_geomean_ms": round(geomean([x["host_model0_ms"] for x in sub]), 2),
            "whole_plan_wb_geomean_ms": round(geomean([x["whole_plan_wb_ms"] for x in sub]), 2),
            "whole_plan_gb_geomean_ms": round(geomean([x["whole_plan_gb_ms"] for x in sub]), 2),
            "oracle_pool_geomean_ms": round(geomean([x["oracle_pool_ms"] for x in sub]), 2),
            "whole_plan_gb_vs_host_model0": round(
                geomean([x["host_model0_ms"] / max(x["whole_plan_gb_ms"], 1e-6) for x in sub]), 4
            ),
            "whole_plan_wb_vs_host_model0": round(
                geomean([x["host_model0_ms"] / max(x["whole_plan_wb_ms"], 1e-6) for x in sub]), 4
            ),
            "n_diff_plan_gb": sum(1 for x in sub if x["whole_plan_gb_diff_plan"]),
            "n_diff_plan_wb": sum(1 for x in sub if x["whole_plan_wb_diff_plan"]),
        }

    summary = {
        "schema": "ggqo.stage7.parallel-decision.v2",
        "native_dir": str(native_dir),
        "primary_scorer": "greybox",
        "pairs": results_by_pair,
        "context_visibility": {
            "summary": ctx_summary,
            "per_query": ctx_vis_rows,
        },
    }
    out_file = out_dir / "summary.json"
    out_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Concise console printout
    for pair_name, pdata in results_by_pair.items():
        print(f"\n================ PARALLEL CANDIDATE: {pair_name} ================")
        for label in ("greybox", "whitebox"):
            sc = pdata["scorers"][label]
            print(f"--- SCORER: {label.upper()} (dev calibrated theta* = {sc['theta_star_dev']:.2f}) ---")
            for sp in ("dev", "val", "overall"):
                ev = sc["evaluations"][sp]["calibrated"]
                ex = sc["evaluations"][sp]["theta_0_05_doc_example"]
                vb = sc["evaluations"][sp]["vs_baselines"]
                print(
                    f"  [{sp:7s}] theta*={ev['theta']:.2f}: picked_par={ev['n_picked_parallel']:2d}/{ev['n_queries']:2d} "
                    f"(launch={ev['n_launched_parallel']:2d}) tot={ev['total_ms_chosen']:8.1f}ms "
                    f"gm={ev['geomean_ms_chosen']}ms vs_m0={ev['geomean_speedup_vs_model_0']}x "
                    f"vs_m2={ev['geomean_speedup_vs_model_2']}x reg>5%={ev['regressions_gt5pct_vs_model_0']} "
                    f"dir_acc={ev['direction_accuracy']} | vs_nd0={vb['vs_native_default_0']}x "
                    f"vs_pg0={vb['vs_prefer_gpu_0']}x vs_nd2={vb['vs_native_default_2']}x vs_cpu0={vb['vs_cpu_0']}x"
                )
                print(
                    f"           (doc 5% ex: picked_par={ex['n_picked_parallel']:2d} tot={ex['total_ms_chosen']:8.1f}ms "
                    f"gm={ex['geomean_ms_chosen']}ms vs_m0={ex['geomean_speedup_vs_model_0']}x reg>5%={ex['regressions_gt5pct_vs_model_0']})"
                )
    print("\n=== CONTEXT VISIBILITY (Serial Pool: native_default_0, prefer_gpu_0, model_0) ===")
    for sp in ("dev", "val", "overall"):
        cs = ctx_summary[sp]
        print(
            f"  [{sp:7s}] host_m0_gm={cs['host_model0_geomean_ms']}ms "
            f"whole_wb_gm={cs['whole_plan_wb_geomean_ms']}ms ({cs['whole_plan_wb_vs_host_model0']}x) "
            f"whole_gb_gm={cs['whole_plan_gb_geomean_ms']}ms ({cs['whole_plan_gb_vs_host_model0']}x) "
            f"oracle_gm={cs['oracle_pool_geomean_ms']}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
