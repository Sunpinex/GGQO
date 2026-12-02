#!/usr/bin/env python3
"""阶段 8 步骤 8.5：原生规划器接入阶段 8 基础可微基数估计器的实机对照（§11.3 第 7 项）。

在 44 条锁定评估查询（单列 29 条阶段 9/11 强制注入子集）上，使用同一套阶段 7 冻结代价模型
（pg_strom.cost_adapter = model + configs/hardware_config.json），交错重复 3 次实测对比：
  - model_0_pgcard  : 原生 PG 基数 + 阶段 7 代价模型, w=0
  - model_0_estcard : 阶段 8 基础估计器基数 + 阶段 7 代价模型, w=0
  - model_2_pgcard  : 原生 PG 基数 + 阶段 7 代价模型, w=2
  - model_2_estcard : 阶段 8 基础估计器基数 + 阶段 7 代价模型, w=2
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ggqo.config import load_env  # noqa: E402
from ggqo.costmodel import load_catalog_stats  # noqa: E402
from ggqo.db import explain_json, result_digest  # noqa: E402
from ggqo.estimator import DiffCardinalityEstimator  # noqa: E402
from ggqo.plan import summarize  # noqa: E402
from ggqo.representation import build_query_graph_from_file  # noqa: E402
from stage7_verify_adapter import parse_audit  # noqa: E402

EVAL_PATH = ROOT / "configs" / "stage5_evaluation.json"
CAP_MASK_PATH = ROOT / "results" / "stage5" / "frozen" / "capability-mask.json"
CATALOG_PATH = ROOT / "configs" / "catalog_stats.json"
HW_PATH = ROOT / "configs" / "hardware_config.json"
BASE_SCANS_PATH = ROOT / "configs" / "stage8_base_scans.json"
CARD_CKPT_PATH = ROOT / "configs" / "stage8_cardinality.pt"
CPU_REF_PATH = ROOT / "results" / "stage5" / "frozen" / "cpu-reference.jsonl"

ARMS = ("model_0_pgcard", "model_0_estcard", "model_2_pgcard", "model_2_estcard")


def arm_gucs(arm: str, card_str: str, *, timeout_s: int, audit: bool = False) -> list[str]:
    w = 2 if "_2_" in arm else 0
    gucs = [
        "SET jit = off",
        "SET pg_strom.enabled = on",
        "SET pg_strom.cpu_fallback = off",
        f"SET max_parallel_workers_per_gather = {w}",
        "SET pg_strom.cost_adapter = model",
        f"SET pg_strom.cost_model_config = '{HW_PATH}'",
        f"SET statement_timeout = '{timeout_s}s'",
    ]
    if "estcard" in arm and card_str:
        gucs.append(f"SET pg_strom.card_estimates = '{card_str}'")
    else:
        gucs.append("SET pg_strom.card_estimates = ''")
    if audit:
        gucs.append("SET pg_strom.cost_adapter_audit = on")
    return gucs


def geomean(vals: list[float]) -> float | None:
    pos = [v for v in vals if v > 0]
    if not pos:
        return None
    return float(math.exp(sum(math.log(v) for v in pos) / len(pos)))


def summarize_cohort(
    qids: list[str],
    records: dict[tuple[str, str], dict[str, Any]],
    ev: dict[str, Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split_name in ("dev", "val", "all"):
        qs = [q for q in qids if split_name == "all" or ev["queries"][q]["split"] == split_name]
        # Only count queries where all 4 arms completed with matching digests (report errors separately!)
        exec_ok = [
            q for q in qs
            if all(records[(q, a)]["status"] == "ok" and records[(q, a)]["digest_match"] for a in ARMS)
        ]
        err_qs = [q for q in qs if q not in exec_ok]

        arm_stats: dict[str, Any] = {}
        for arm in ARMS:
            ms_list = [records[(q, arm)]["median_exec_ms"] for q in exec_ok]
            tot_cand = sum(records[(q, arm)]["audit_candidates"] for q in qs)
            tot_fb = sum(records[(q, arm)]["audit_fallbacks"] for q in qs)
            arm_stats[arm] = {
                "executable": len(exec_ok),
                "total": len(qs),
                "total_ms": round(sum(ms_list), 2),
                "geomean_ms": round(geomean(ms_list), 3) if ms_list else None,
                "gpu_enabled_queries": sum(1 for q in exec_ok if records[(q, arm)]["gpu_executed_nodes"] > 0),
                "parallel_launched_queries": sum(1 for q in exec_ok if records[(q, arm)]["workers_launched"] > 0),
                "adapter_candidates": tot_cand,
                "adapter_fallbacks": tot_fb,
                "fallback_rate": (tot_fb / tot_cand) if tot_cand else 0.0,
            }

        pairs: dict[str, Any] = {}
        for base_arm, est_arm in [("model_0_pgcard", "model_0_estcard"), ("model_2_pgcard", "model_2_estcard")]:
            ratios = []
            wins = losses = ties = changed = 0
            per_q = []
            for q in exec_ok:
                t_pg = records[(q, base_arm)]["median_exec_ms"]
                t_es = records[(q, est_arm)]["median_exec_ms"]
                ratio = t_pg / max(t_es, 1e-6)
                ratios.append(ratio)
                plan_diff = records[(q, base_arm)]["plan_sha256"] != records[(q, est_arm)]["plan_sha256"]
                if plan_diff:
                    changed += 1
                if ratio >= 1.05:
                    wins += 1
                elif ratio <= 1.0 / 1.05:
                    losses += 1
                else:
                    ties += 1
                per_q.append({
                    "qid": q, "pgcard_ms": round(t_pg, 2), "estcard_ms": round(t_es, 2),
                    "speedup": round(ratio, 4), "plan_changed": plan_diff,
                })
            pairs[f"{est_arm}_vs_{base_arm}"] = {
                "geomean_speedup": round(geomean(ratios), 4) if ratios else None,
                "wins_gt5pct": wins,
                "losses_gt5pct": losses,
                "ties_within5pct": ties,
                "plan_changed_queries": changed,
                "top_gains": sorted(per_q, key=lambda x: -x["speedup"])[:5],
                "top_regressions": sorted(per_q, key=lambda x: x["speedup"])[:5],
            }

        out[split_name] = {
            "total_queries": len(qs),
            "executable_queries": len(exec_ok),
            "non_executable_queries": err_qs,
            "arms": arm_stats,
            "comparisons": pairs,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output directory under results_local/stage8/")
    ap.add_argument("--resume-from", default="", help="Optional partial directory to copy completed 4-arm queries from")
    ap.add_argument("--verify-digests-only", action="store_true", help="Re-check result digests against cpu-reference and rewrite summary.json")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--timeout-s", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    resumed_records: dict[tuple[str, str], dict[str, Any]] = {}
    resumed_plans: dict[tuple[str, str], dict[str, Any]] = {}
    if args.resume_from:
        prev = Path(args.resume_from)
        if (prev / "records.jsonl").exists():
            for line in (prev / "records.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    resumed_records[(r["query_id"], r["arm"])] = r
        if (prev / "explain_plans.jsonl").exists():
            for line in (prev / "explain_plans.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    p = json.loads(line)
                    resumed_plans[(p["query_id"], p["arm"])] = p

    env = load_env(ROOT / "configs" / "local.yaml")
    ev = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    cap = json.loads(CAP_MASK_PATH.read_text(encoding="utf-8"))
    cat = load_catalog_stats(CATALOG_PATH)
    bscan = json.loads(BASE_SCANS_PATH.read_text(encoding="utf-8"))["queries"]
    est, _ = DiffCardinalityEstimator.load_checkpoint(CARD_CKPT_PATH)

    cpu_digests: dict[str, tuple[int, int]] = {}
    with CPU_REF_PATH.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                qk = f"{r['query']['bench']}:{int(r['query']['id'])}"
                res_d = r.get("result") or {}
                if "n" in res_d and "hash" in res_d:
                    cpu_digests[qk] = (int(res_d["n"]), int(res_d["hash"]))

    q44 = ev["cohorts"]["stage7_native_cost_competition"]
    q29 = ev["cohorts"]["stage9_stage11_forced_injection"]
    rng = random.Random(args.seed)

    records: dict[tuple[str, str], dict[str, Any]] = {}
    rec_path = out_dir / "records.jsonl"
    plans_path = out_dir / "explain_plans.jsonl"

    if args.verify_digests_only:
        existing = [json.loads(l) for l in rec_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in existing:
            records[(r["query_id"], r["arm"])] = r
        for qk in q44:
            info = ev["queries"][qk]
            bench, qid = qk.split(":")
            sql = (ROOT / info["sql"]).read_text(encoding="utf-8").strip().rstrip(";")
            g = build_query_graph_from_file(
                ROOT / info["sql"], bench=bench, query_id=qid,
                catalog_stats=cat,
                scan_rows={a: v["plan_rows"] for a, v in bscan[qk].items()},
                scan_widths={a: v["width"] for a, v in bscan[qk].items()},
                capability_mask=cap,
            )
            subsets = est.predict_all_connected_subsets(g)
            card_str = ";".join(f"{','.join(k)}={v:.2f}" for k, v in sorted(subsets.items()))
            ref = cpu_digests.get(qk)
            for arm in ARMS:
                rec = records[(qk, arm)]
                if rec["status"] != "ok":
                    rec["digest_match"] = False
                    continue
                nrows, dig, _ = result_digest(env, bench, sql, arm_gucs(arm, card_str, timeout_s=args.timeout_s))
                rec["observed_digest"] = {"n": nrows, "hash": dig}
                rec["digest_match"] = (ref is not None and (nrows, dig) == ref)
        with rec_path.open("w", encoding="utf-8") as rf:
            for qk in q44:
                for arm in ARMS:
                    rf.write(json.dumps(records[(qk, arm)], ensure_ascii=False) + "\n")
        summary = {
            "schema": "ggqo.stage8.native-card-control.v1",
            "reps": args.reps,
            "timeout_s": args.timeout_s,
            "seed": args.seed,
            "cohort_44": summarize_cohort(q44, records, ev),
            "cohort_29": summarize_cohort(q29, records, ev),
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("=== Stage 8 Native Planner Cardinality Control Summary (Verified Digests) ===")
        for cname in ("cohort_44", "cohort_29"):
            print(f"\n--- {cname} ---")
            for sp in ("dev", "val", "all"):
                s = summary[cname][sp]
                c0 = s["comparisons"]["model_0_estcard_vs_model_0_pgcard"]
                c2 = s["comparisons"]["model_2_estcard_vs_model_2_pgcard"]
                a0p, a0e = s["arms"]["model_0_pgcard"], s["arms"]["model_0_estcard"]
                a2p, a2e = s["arms"]["model_2_pgcard"], s["arms"]["model_2_estcard"]
                print(
                    f"  [{sp:3s}] ok={s['executable_queries']}/{s['total_queries']} | "
                    f"w0: {a0p['geomean_ms']} -> {a0e['geomean_ms']} ms (tot {a0p['total_ms']} -> {a0e['total_ms']}, x{c0['geomean_speedup']}, W/L/T={c0['wins_gt5pct']}/{c0['losses_gt5pct']}/{c0['ties_within5pct']}, diff={c0['plan_changed_queries']}, fb={a0e['adapter_fallbacks']}/{a0e['adapter_candidates']}) | "
                    f"w2: {a2p['geomean_ms']} -> {a2e['geomean_ms']} ms (tot {a2p['total_ms']} -> {a2e['total_ms']}, x{c2['geomean_speedup']}, W/L/T={c2['wins_gt5pct']}/{c2['losses_gt5pct']}/{c2['ties_within5pct']}, diff={c2['plan_changed_queries']}, fb={a2e['adapter_fallbacks']}/{a2e['adapter_candidates']})"
                )
        return 0

    with rec_path.open("w", encoding="utf-8") as rf, plans_path.open("w", encoding="utf-8") as pf:
        for idx, qk in enumerate(q44, 1):
            info = ev["queries"][qk]
            bench, qid = qk.split(":")
            if all((qk, a) in resumed_records and (qk, a) in resumed_plans for a in ARMS):
                for a in ARMS:
                    records[(qk, a)] = resumed_records[(qk, a)]
                    rf.write(json.dumps(records[(qk, a)], ensure_ascii=False) + "\n")
                    pf.write(json.dumps(resumed_plans[(qk, a)], ensure_ascii=False) + "\n")
                rf.flush()
                pf.flush()
                if all(records[(qk, a)]["status"] == "ok" for a in ARMS):
                    print(
                        f"[{idx:2d}/44] {qk:10s} [{info['split']}] [resumed] "
                        f"w0: {records[(qk,'model_0_pgcard')]['median_exec_ms']:7.1f} -> {records[(qk,'model_0_estcard')]['median_exec_ms']:7.1f} ms | "
                        f"w2: {records[(qk,'model_2_pgcard')]['median_exec_ms']:7.1f} -> {records[(qk,'model_2_estcard')]['median_exec_ms']:7.1f} ms",
                        flush=True,
                    )
                else:
                    print(f"[{idx:2d}/44] {qk:10s} [{info['split']}] [resumed] NON-OK", flush=True)
                continue

            sql = (ROOT / info["sql"]).read_text(encoding="utf-8").strip().rstrip(";")
            g = build_query_graph_from_file(
                ROOT / info["sql"], bench=bench, query_id=qid,
                catalog_stats=cat,
                scan_rows={a: v["plan_rows"] for a, v in bscan[qk].items()},
                scan_widths={a: v["width"] for a, v in bscan[qk].items()},
                capability_mask=cap,
            )
            subsets = est.predict_all_connected_subsets(g)
            card_str = ";".join(f"{','.join(k)}={v:.2f}" for k, v in sorted(subsets.items()))

            # 1. Plain EXPLAIN audit pass for all 4 arms
            audit_info: dict[str, dict[str, Any]] = {}
            for arm in ARMS:
                gucs_a = arm_gucs(arm, card_str, timeout_s=args.timeout_s, audit=True)
                plan_a, res_a = explain_json(env, bench, sql, gucs_a, analyze=False)
                audit_parsed = parse_audit(res_a.err)
                cands = audit_parsed["candidates"]
                n_fb = sum(1 for c in cands if c.get("adapter") == "fallback")
                n_ov = sum(1 for l in res_a.err.splitlines() if "GGQO card_override" in l)
                root_a = plan_a["Plan"] if "Plan" in plan_a else plan_a
                summ_a = summarize(root_a)
                audit_info[arm] = {
                    "candidates": len(cands),
                    "fallbacks": n_fb,
                    "overrides_fired": n_ov,
                    "plan_sha256": summ_a["plan_sha256"],
                    "plan": root_a,
                }
                pf.write(json.dumps({
                    "query_id": qk, "bench": bench, "split": info["split"],
                    "arm": arm, "plan": root_a,
                }, ensure_ascii=False) + "\n")

            # 2. Warmup + interleaved 3 reps across all 4 arms
            exec_times: dict[str, list[float]] = {a: [] for a in ARMS}
            errors: dict[str, str | None] = {a: None for a in ARMS}
            last_summ: dict[str, dict[str, Any]] = {a: {} for a in ARMS}

            for arm in ARMS:
                try:
                    explain_json(env, bench, sql, arm_gucs(arm, card_str, timeout_s=args.timeout_s), analyze=True)
                except Exception as exc:
                    errors[arm] = str(exc).splitlines()[0][:240]

            for _rep in range(args.reps):
                order_arms = list(ARMS)
                rng.shuffle(order_arms)
                for arm in order_arms:
                    if errors[arm] is not None:
                        continue
                    try:
                        p_ex, _r_ex = explain_json(
                            env, bench, sql, arm_gucs(arm, card_str, timeout_s=args.timeout_s), analyze=True
                        )
                        exec_times[arm].append(float(p_ex.get("Execution Time", 0.0)))
                        last_summ[arm] = summarize(p_ex["Plan"])
                    except Exception as exc:
                        errors[arm] = str(exc).splitlines()[0][:240]

            # 3. Result digest verification against Stage 5 CPU reference
            digests_ok: dict[str, bool] = {}
            for arm in ARMS:
                if errors[arm] is not None:
                    digests_ok[arm] = False
                    continue
                try:
                    nrows, dig, _ = result_digest(env, bench, sql, arm_gucs(arm, card_str, timeout_s=args.timeout_s))
                    ref = cpu_digests.get(qk)
                    digests_ok[arm] = (ref is not None and (nrows, dig) == ref)
                except Exception as exc:
                    errors[arm] = str(exc).splitlines()[0][:240]
                    digests_ok[arm] = False

            for arm in ARMS:
                ok = errors[arm] is None and len(exec_times[arm]) == args.reps
                rec = {
                    "query_id": qk,
                    "bench": bench,
                    "split": info["split"],
                    "in_29_cohort": qk in q29,
                    "arm": arm,
                    "status": "ok" if ok else "error",
                    "error": errors[arm],
                    "exec_ms_samples": exec_times[arm],
                    "median_exec_ms": float(statistics.median(exec_times[arm])) if ok else None,
                    "digest_match": digests_ok[arm],
                    "plan_sha256": audit_info[arm]["plan_sha256"],
                    "audit_candidates": audit_info[arm]["candidates"],
                    "audit_fallbacks": audit_info[arm]["fallbacks"],
                    "card_overrides_fired": audit_info[arm]["overrides_fired"],
                    "card_subsets_provided": len(subsets),
                    "gpu_executed_nodes": last_summ[arm].get("gpu_executed_nodes", 0),
                    "workers_launched": last_summ[arm].get("workers_launched", 0),
                }
                records[(qk, arm)] = rec
                rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            rf.flush()
            pf.flush()

            if ok := all(records[(qk, a)]["status"] == "ok" for a in ARMS):
                print(
                    f"[{idx:2d}/44] {qk:10s} [{info['split']}] "
                    f"w0: {records[(qk,'model_0_pgcard')]['median_exec_ms']:7.1f} -> {records[(qk,'model_0_estcard')]['median_exec_ms']:7.1f} ms | "
                    f"w2: {records[(qk,'model_2_pgcard')]['median_exec_ms']:7.1f} -> {records[(qk,'model_2_estcard')]['median_exec_ms']:7.1f} ms "
                    f"(ov={audit_info['model_0_estcard']['overrides_fired']})",
                    flush=True,
                )
            else:
                print(f"[{idx:2d}/44] {qk:10s} [{info['split']}] NON-OK: { {a: records[(qk,a)]['error'] for a in ARMS if records[(qk,a)]['error']} }", flush=True)

    summary = {
        "schema": "ggqo.stage8.native-card-control.v1",
        "reps": args.reps,
        "timeout_s": args.timeout_s,
        "seed": args.seed,
        "cohort_44": summarize_cohort(q44, records, ev),
        "cohort_29": summarize_cohort(q29, records, ev),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Stage 8 Native Planner Cardinality Control Summary ===")
    for cname in ("cohort_44", "cohort_29"):
        print(f"\n--- {cname} ---")
        for sp in ("dev", "val", "all"):
            s = summary[cname][sp]
            c0 = s["comparisons"]["model_0_estcard_vs_model_0_pgcard"]
            c2 = s["comparisons"]["model_2_estcard_vs_model_2_pgcard"]
            a0p, a0e = s["arms"]["model_0_pgcard"], s["arms"]["model_0_estcard"]
            a2p, a2e = s["arms"]["model_2_pgcard"], s["arms"]["model_2_estcard"]
            print(
                f"  [{sp:3s}] ok={s['executable_queries']}/{s['total_queries']} | "
                f"w0: {a0p['geomean_ms']} -> {a0e['geomean_ms']} ms (x{c0['geomean_speedup']}, W/L/T={c0['wins_gt5pct']}/{c0['losses_gt5pct']}/{c0['ties_within5pct']}, diff={c0['plan_changed_queries']}) | "
                f"w2: {a2p['geomean_ms']} -> {a2e['geomean_ms']} ms (x{c2['geomean_speedup']}, W/L/T={c2['wins_gt5pct']}/{c2['losses_gt5pct']}/{c2['ties_within5pct']}, diff={c2['plan_changed_queries']})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
