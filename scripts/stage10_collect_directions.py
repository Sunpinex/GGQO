#!/usr/bin/env python3
"""阶段 10 步骤 10.2：仅在 dev 集按固定预算采集配对交错参考方向标签（零接触 val 与 43 条 test）。

严格规则（对应《实验设计》§7.2–§7.3、§11.3 阶段 10 第 2–3 步）：
1. 强制校验 split == "dev"，绝不接触 val 或 test；
2. 锚点计划取自阶段 9 冻结联合搜索器在 dev 集上的真实落点（w=0 / w=2），
   对每个锚点按变量块（device / algo_dir / structure / residency）生成合法单步扰动，
   先经轻量 EXPLAIN 预检确认宿主精确接受目标计划，再按固定上限抽样；
3. 对每对 (anchor, pert) 按预注册随机交错顺序（AB/BA 随机翻转）执行 R 次实机 EXPLAIN ANALYZE，
   核对结果摘要一致性，计算中位对数差、标准误与单侧 UCB 不可判定标记；
4. 同时从每次实跑的 EXPLAIN ANALYZE 计划树中提取真实连接基数，写入共享记录文件，
   确保步骤 10.3 的四类训练目标（含 q_error）在完全相同的真实执行次数与数据访问口径下公平比较。
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.costmodel import load_catalog_stats, pg_parallel_divisor  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402
from ggqo.direction import (  # noqa: E402
    PERTURBATION_BLOCKS,
    assert_train_splits_only,
    compute_paired_direction_stats,
    generate_grouped_perturbations,
    serialize_discrete_plan,
)
from ggqo.plan import logical_plan, partition_scan_aliases, placement_mismatches, summarize  # noqa: E402
from ggqo.representation import (  # noqa: E402
    DiscretePlan,
    build_query_graph_from_file,
)
from ggqo.search import (  # noqa: E402
    JointPlanSearcher,
    SearchConfig,
    build_injection_gucs,
    load_stage9_models,
    plan_signature,
)

EVAL_PATH = ROOT / "configs" / "stage5_evaluation.json"
CAP_MASK_PATH = ROOT / "results" / "stage5" / "frozen" / "capability-mask.json"
CATALOG_PATH = ROOT / "configs" / "catalog_stats.json"
HW_PATH = ROOT / "configs" / "hardware_config.json"
RESIDUAL_PATH = ROOT / "configs" / "stage6_residual.pt"
CARD_PATH = ROOT / "configs" / "stage8_cardinality.pt"
BASE_SCANS_PATH = ROOT / "configs" / "stage8_base_scans.json"
CPU_REF_PATH = ROOT / "results" / "stage5" / "frozen" / "cpu-reference.jsonl"


def _load_cpu_digests() -> tuple[dict[str, tuple[int, int]], dict[str, dict[str, Any]]]:
    digests: dict[str, tuple[int, int]] = {}
    plans: dict[str, dict[str, Any]] = {}
    for line in CPU_REF_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        qk = f"{r['query']['bench']}:{int(r['query']['id'])}"
        digests[qk] = (int(r["result"]["n"]), int(r["result"]["hash"]))
        plans[qk] = r["actual"]["plan"]
    return digests, plans


def extract_join_cards_from_plan(plan: dict[str, Any]) -> dict[str, dict[str, float]]:
    """从任意实跑 CPU / GPU / 混合 EXPLAIN ANALYZE 计划中提取可靠中间连接真实总行数。"""
    labels: dict[str, dict[str, float]] = {}
    root = plan["Plan"] if "Plan" in plan else plan

    def _alias_set(node: dict[str, Any]) -> tuple[str, ...]:
        s: set[str] = set()

        def _w(cur: dict[str, Any]) -> None:
            a = cur.get("Alias")
            if isinstance(a, str) and a:
                s.add(a.lower())
            for ch in cur.get("Plans") or []:
                _w(ch)

        _w(node)
        return tuple(sorted(s))

    def _visit(node: dict[str, Any], par_w: int = 0, in_nl_inner: bool = False) -> None:
        nt = node.get("Node Type", "")
        next_w = int(node.get("Workers Planned") or 0) if nt in ("Gather", "Gather Merge") else par_w
        loops = float(node.get("Actual Loops") or 0.0)
        arows = node.get("Actual Rows")
        prows = node.get("Plan Rows")
        par_aw = bool(node.get("Parallel Aware", False))
        children = node.get("Plans") or []

        is_join = nt in ("Hash Join", "Merge Join", "Nested Loop")
        if nt == "Custom Scan" and "GpuJoin" in str(node.get("Custom Plan Provider", "")):
            is_join = True

        if (not in_nl_inner) and is_join and loops > 0 and arows is not None and prows is not None:
            if par_aw and par_w > 0:
                tot_act = float(arows) * loops
                tot_plan = float(prows) * pg_parallel_divisor(par_w)
            else:
                tot_act = float(arows)
                tot_plan = float(prows)
            als = _alias_set(node)
            if len(als) >= 2:
                key = ",".join(als)
                # 若同一子集出现多次（如外层节点重复覆盖），优先保留非 0 观测
                if key not in labels or tot_act > labels[key]["actual_rows"]:
                    labels[key] = {
                        "actual_rows": max(0.0, tot_act),
                        "plan_rows": max(0.0, tot_plan),
                    }

        for idx, ch in enumerate(children):
            _visit(ch, next_w, in_nl_inner or (nt == "Nested Loop" and idx == 1))

    _visit(root)
    return labels


def _preflight_plan(env: Any, bench: str, sql: str, dplan: DiscretePlan) -> bool:
    gucs, _dm, norm = build_injection_gucs(dplan, timeout_s=10)
    stmt = f"EXPLAIN (FORMAT JSON, VERBOSE) {sql.strip().rstrip(';')}"
    res = run_psql(env, bench, list(gucs) + [stmt], timeout_s=15.0)
    if res.rc != 0 or not res.out.strip():
        return False
    try:
        doc = json.loads(res.out)[0]
        root_p = doc["Plan"] if "Plan" in doc else doc
        obs = logical_plan(root_p, partition_scan_aliases(res.err))
        summ = summarize(root_p, obs)
        mism = placement_mismatches(norm, obs, summ, planned=True)
        return len(mism) == 0
    except Exception:
        return False


def _exec_plan_once(
    env: Any,
    bench: str,
    sql: str,
    dplan: DiscretePlan,
    timeout_s: float,
) -> dict[str, Any]:
    gucs, _dm, _norm = build_injection_gucs(dplan, timeout_s=max(1, int(round(timeout_s))))
    stmt = f"EXPLAIN (ANALYZE, FORMAT JSON, VERBOSE, BUFFERS) {sql.strip().rstrip(';')}"
    t0 = time.perf_counter()
    res = run_psql(env, bench, list(gucs) + [stmt], timeout_s=timeout_s + 5.0)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if res.rc != 0 or not res.out.strip():
        err_s = str(res.err or "")
        is_to = (
            res.rc == 124
            or ("statement timeout" in err_s.lower())
            or ("canceling statement" in err_s.lower())
            or (wall_ms >= timeout_s * 900.0)
        )
        return {
            "ok": False,
            "timed_out": is_to,
            "exec_ms": timeout_s * 1000.0 if is_to else wall_ms,
            "err": err_s[:240],
        }
    try:
        plan = json.loads(res.out)[0]
    except Exception as exc:
        return {"ok": False, "timed_out": False, "exec_ms": wall_ms, "err": str(exc)}
    ms = float(plan.get("Execution Time", wall_ms))
    return {"ok": True, "timed_out": False, "exec_ms": ms, "plan": plan}


def _select_balanced_perturbations(
    grouped: dict[str, list[dict[str, Any]]],
    env: Any,
    bench: str,
    sql: str,
    *,
    per_block_quota: dict[str, int],
    max_total: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], int]:
    """按变量块配额对合法扰动做轻预检并抽样，避免单一变量块垄断固定预算。"""
    preflights = 0
    selected_by_blk: dict[str, list[dict[str, Any]]] = {b: [] for b in PERTURBATION_BLOCKS}
    leftovers: list[dict[str, Any]] = []

    for blk in PERTURBATION_BLOCKS:
        cands = list(grouped.get(blk, []))
        # 对 algo_dir 优先保留 algo: / idx_nl: / swap: 的多样组合
        rng.shuffle(cands)
        if blk == "algo_dir":
            cands.sort(key=lambda x: (0 if x["name"].startswith(("algo:", "idx_nl:")) else 1))
        quota = int(per_block_quota.get(blk, 0))
        checked_in_blk = 0
        for cand in cands:
            if len(selected_by_blk[blk]) >= quota and checked_in_blk >= quota + 3:
                break
            preflights += 1
            checked_in_blk += 1
            if _preflight_plan(env, bench, sql, cand["plan"]):
                if len(selected_by_blk[blk]) < quota:
                    selected_by_blk[blk].append(cand)
                else:
                    leftovers.append(cand)
            if checked_in_blk >= max(8, quota * 4):
                break

    chosen: list[dict[str, Any]] = []
    for blk in PERTURBATION_BLOCKS:
        chosen.extend(selected_by_blk[blk])
    if len(chosen) < max_total and leftovers:
        rng.shuffle(leftovers)
        chosen.extend(leftovers[: max_total - len(chosen)])
    return chosen[:max_total], preflights


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output dir under results_local/stage10/")
    ap.add_argument("--queries", default="", help="Optional comma-separated dev query IDs (e.g. job:60)")
    ap.add_argument("--workers", default="2,0", help="Comma-separated anchor worker modes (default: 2,0)")
    ap.add_argument("--max-perts-primary", type=int, default=6, help="Max preflight-valid perts for primary anchor")
    ap.add_argument("--max-perts-secondary", type=int, default=3, help="Max preflight-valid perts for secondary anchor")
    ap.add_argument("--reps", type=int, default=3, help="Interleaved paired reps R per (anchor, pert)")
    ap.add_argument("--timeout-s", type=float, default=10.0, help="Per-run timeout in seconds (right-censored)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t_wall0 = time.perf_counter()

    env = load_env(ROOT / "configs" / "local.yaml")
    catalog_stats = load_catalog_stats(CATALOG_PATH)
    cap_mask = json.loads(CAP_MASK_PATH.read_text(encoding="utf-8"))
    bscans = json.loads(BASE_SCANS_PATH.read_text(encoding="utf-8"))["queries"]
    ev = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    cpu_digests, _cpu_plans = _load_cpu_digests()

    cost_model, estimator, _ = load_stage9_models(HW_PATH, RESIDUAL_PATH, CARD_PATH)
    searcher = JointPlanSearcher(cost_model, estimator)

    # 锁定 dev-only 多表查询名单
    locked29 = list(ev["cohorts"]["stage9_stage11_forced_injection"])
    dev_locked = [q for q in locked29 if ev["queries"][q]["split"] == "dev"]
    if args.queries.strip():
        req = [x.strip() for x in args.queries.split(",") if x.strip()]
        splits_req = [ev["queries"][q]["split"] for q in req]
        assert_train_splits_only(splits_req, context="stage10_collect_directions --queries")
        target_qids = req
    else:
        assert_train_splits_only([ev["queries"][q]["split"] for q in dev_locked], context="stage10_collect_directions default")
        target_qids = dev_locked

    worker_modes = [int(x.strip()) for x in args.workers.split(",") if x.strip()]
    rng = random.Random(args.seed)

    anchors_out: list[dict[str, Any]] = []
    card_trees_out: list[dict[str, Any]] = []
    seen_card_sigs: set[tuple[str, str]] = set()

    total_preflights = 0
    total_real_execs = 0
    total_pairs = 0
    total_det = 0
    total_censored = 0
    by_block_counts: dict[str, dict[str, int]] = {b: {"total": 0, "det": 0} for b in PERTURBATION_BLOCKS}

    for qi, qk in enumerate(target_qids, 1):
        meta_q = ev["queries"][qk]
        assert meta_q["split"] == "dev", f"Non-dev query {qk}!"
        bench, qnum = qk.split(":")
        sql_path = ROOT / meta_q["sql"]
        sql = sql_path.read_text(encoding="utf-8")
        sc = bscans[qk]
        g = build_query_graph_from_file(
            sql_path,
            bench=bench,
            query_id=qnum,
            catalog_stats=catalog_stats,
            scan_rows={a: v["plan_rows"] for a, v in sc.items()},
            scan_widths={a: v["width"] for a, v in sc.items()},
            capability_mask=cap_mask,
        )
        if g.n < 2:
            print(f"[{qi}/{len(target_qids)}] {qk}: skip single-table (n={g.n})", flush=True)
            continue

        # 逐并行度从冻结阶段 9 联合搜索器生成真实决策锚点
        for w_idx, w in enumerate(worker_modes):
            cfg = SearchConfig(
                restarts=4,
                steps_per_restart=35,
                local_refine_max_steps=30,
                workers=w,
                seed=42,
            )
            s_out = searcher.search(g, config=cfg)
            # 找第一个通过预检的锚点候选（与 PlanInjector 顺序一致）
            anchor_plan: DiscretePlan | None = None
            for cand in s_out.candidates:
                total_preflights += 1
                if _preflight_plan(env, bench, sql, cand.plan):
                    anchor_plan = cand.plan
                    break
            if anchor_plan is None:
                print(f"[{qi}/{len(target_qids)}] {qk} w={w}: no preflight-valid anchor, skip", flush=True)
                continue

            grouped = generate_grouped_perturbations(g, anchor_plan, respect_cache_mask=True, require_device_map=True)
            is_primary = (w_idx == 0)
            max_p = args.max_perts_primary if is_primary else args.max_perts_secondary
            quota = (
                {"device": 2, "algo_dir": 2, "structure": 2, "residency": 0}
                if is_primary
                else {"device": 1, "algo_dir": 1, "structure": 1, "residency": 0}
            )
            chosen_perts, n_pf = _select_balanced_perturbations(
                grouped, env, bench, sql, per_block_quota=quota, max_total=max_p, rng=rng,
            )
            total_preflights += n_pf
            if not chosen_perts:
                print(f"[{qi}/{len(target_qids)}] {qk} w={w}: 0 preflight-valid perturbations", flush=True)
                continue

            # 校验锚点摘要一致性一次（仅首次，确保结果语义 100% 正确）
            anc_gucs_no_to, _dm0, _nm0 = build_injection_gucs(anchor_plan, timeout_s=max(20, int(round(args.timeout_s))))
            try:
                n_dig, h_dig, r_dig = result_digest(env, bench, sql, anc_gucs_no_to)
                if r_dig.rc == 0 and qk in cpu_digests and (n_dig, h_dig) != cpu_digests[qk]:
                    print(f"  WARN {qk} w={w}: anchor digest mismatch, skipping anchor", flush=True)
                    continue
            except Exception as exc:
                print(f"  WARN {qk} w={w}: anchor digest check error ({exc}), skipping anchor", flush=True)
                continue

            # 同锚点随机完全区组交错实测（RCBD）：每轮 r 对 [A, P_0, ..., P_{V-1}] 独立随机洗牌，
            # 既保证每对 (A, P_i) 同轮随机交错消偏，又避免同一锚点在单轮内被重复执行 V 次。
            n_perts = len(chosen_perts)
            anc_round_ms: list[float] = []
            anc_round_to: list[bool] = []
            pert_round_ms: list[list[float]] = [[] for _ in range(n_perts)]
            pert_round_to: list[bool] = [False] * n_perts
            pert_hard_err: list[bool] = [False] * n_perts
            pert_plan_objs: list[dict[str, Any] | None] = [None] * n_perts
            round_orders: list[list[str]] = []
            anchor_recorded_plan: dict[str, Any] | None = None
            anchor_hard_err = False

            for r_idx in range(args.reps):
                active_tags: list[str] = ["A"] + [
                    f"P{i}" for i in range(n_perts)
                    if (not pert_hard_err[i]) and (not pert_round_to[i])
                ]
                rng.shuffle(active_tags)
                round_orders.append(list(active_tags))

                r_anc_ms: float | None = None
                r_anc_to = False
                r_p_vals: dict[int, tuple[float, bool]] = {}

                for tag in active_tags:
                    if tag == "A":
                        ev_run = _exec_plan_once(env, bench, sql, anchor_plan, timeout_s=args.timeout_s)
                        total_real_execs += 1
                        if not ev_run["ok"] and not ev_run["timed_out"]:
                            anchor_hard_err = True
                            break
                        r_anc_ms = ev_run["exec_ms"]
                        r_anc_to = bool(ev_run["timed_out"])
                        if (not r_anc_to) and anchor_recorded_plan is None and "plan" in ev_run:
                            anchor_recorded_plan = ev_run["plan"]
                    else:
                        pi = int(tag[1:])
                        ev_run = _exec_plan_once(env, bench, sql, chosen_perts[pi]["plan"], timeout_s=args.timeout_s)
                        total_real_execs += 1
                        if not ev_run["ok"] and not ev_run["timed_out"]:
                            pert_hard_err[pi] = True
                            continue
                        r_p_vals[pi] = (ev_run["exec_ms"], bool(ev_run["timed_out"]))
                        if (not ev_run["timed_out"]) and pert_plan_objs[pi] is None and "plan" in ev_run:
                            pert_plan_objs[pi] = ev_run["plan"]

                if anchor_hard_err or r_anc_ms is None:
                    break
                anc_round_ms.append(r_anc_ms)
                anc_round_to.append(r_anc_to)
                for pi, (p_ms, p_to) in r_p_vals.items():
                    pert_round_ms[pi].append(p_ms)
                    if p_to:
                        pert_round_to[pi] = True
                if r_anc_to:
                    break

            if anchor_hard_err or not anc_round_ms:
                continue

            pert_results: list[dict[str, Any]] = []
            for pi, pr in enumerate(chosen_perts):
                if pert_hard_err[pi] or not pert_round_ms[pi]:
                    continue
                k_r = len(pert_round_ms[pi])
                a_runs = anc_round_ms[:k_r]
                p_runs = pert_round_ms[pi]
                a_to_any = any(anc_round_to[:k_r])
                p_to_any = bool(pert_round_to[pi])

                stats = compute_paired_direction_stats(
                    a_runs,
                    p_runs,
                    step_size=pr["step_size"],
                    timeout_ms=args.timeout_s * 1000.0,
                    anchor_timed_out=a_to_any,
                    pert_timed_out=p_to_any,
                )
                total_pairs += 1
                if stats["determinate"]:
                    total_det += 1
                if stats["censored"]:
                    total_censored += 1
                by_block_counts[pr["block"]]["total"] += 1
                if stats["determinate"]:
                    by_block_counts[pr["block"]]["det"] += 1

                p_plan_obj = pert_plan_objs[pi]
                if p_plan_obj is not None:
                    dmap_p = plan_signature(pr["plan"])
                    if (qk, dmap_p) not in seen_card_sigs:
                        seen_card_sigs.add((qk, dmap_p))
                        jcards = extract_join_cards_from_plan(p_plan_obj)
                        if jcards:
                            card_trees_out.append({
                                "query_id": qk,
                                "split": "dev",
                                "source": f"stage10_pert:{pr['block']}:{pr['name']}",
                                "workers": w,
                                "plan": serialize_discrete_plan(pr["plan"]),
                                "join_cards": jcards,
                            })

                pert_results.append({
                    "block": pr["block"],
                    "name": pr["name"],
                    "step_size": pr["step_size"],
                    "delta_vec": pr["delta_vec"],
                    "round_orders": round_orders[:k_r],
                    "anchor_runs_ms": [round(x, 3) for x in a_runs],
                    "pert_runs_ms": [round(x, 3) for x in p_runs],
                    "plan": serialize_discrete_plan(pr["plan"]),
                    **stats,
                })

            if anchor_recorded_plan is not None:
                dmap_a = plan_signature(anchor_plan)
                if (qk, dmap_a) not in seen_card_sigs:
                    seen_card_sigs.add((qk, dmap_a))
                    jcards_a = extract_join_cards_from_plan(anchor_recorded_plan)
                    if jcards_a:
                        card_trees_out.append({
                            "query_id": qk,
                            "split": "dev",
                            "source": f"stage10_anchor:w{w}",
                            "workers": w,
                            "plan": serialize_discrete_plan(anchor_plan),
                            "join_cards": jcards_a,
                        })

            if pert_results:
                anc_med = float(statistics.median(anc_round_ms))
                anchors_out.append({
                    "anchor_id": f"{qk}:w{w}",
                    "query_id": qk,
                    "split": "dev",
                    "workers": w,
                    "anchor_med_ms": round(anc_med, 3),
                    "anchor_plan": serialize_discrete_plan(anchor_plan),
                    "perturbations": pert_results,
                })
                n_det_a = sum(1 for x in pert_results if x["determinate"])
                blk_str = ",".join(f"{b}:{sum(1 for x in pert_results if x['block']==b)}" for b in ("device", "algo_dir", "structure"))
                print(f"[{qi:2d}/{len(target_qids)}] {qk:8s} w={w}: anc={anc_med:7.1f}ms, pairs={len(pert_results)} ({blk_str}), det={n_det_a}/{len(pert_results)}", flush=True)

    wall_s = time.perf_counter() - t_wall0
    anchors_path = out_dir / "paired_directions.jsonl"
    with anchors_path.open("w", encoding="utf-8") as fh:
        for a in anchors_out:
            fh.write(json.dumps(a, ensure_ascii=False) + "\n")

    cards_path = out_dir / "collected_card_trees.jsonl"
    with cards_path.open("w", encoding="utf-8") as fh:
        for c in card_trees_out:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    summary = {
        "schema": "ggqo.stage10.direction-labels.v1",
        "splits_used": ["dev"],
        "val_queries_touched": 0,
        "test_queries_touched": 0,
        "target_queries": target_qids,
        "n_anchors": len(anchors_out),
        "total_pairs": total_pairs,
        "total_determinate": total_det,
        "determinate_rate": round(total_det / total_pairs, 4) if total_pairs else 0.0,
        "indeterminate_rate": round(1.0 - total_det / total_pairs, 4) if total_pairs else 0.0,
        "total_censored": total_censored,
        "by_block": {
            b: {
                **cnt,
                "det_rate": round(cnt["det"] / cnt["total"], 4) if cnt["total"] else 0.0,
            }
            for b, cnt in by_block_counts.items()
            if cnt["total"] > 0
        },
        "collected_card_trees": len(card_trees_out),
        "acquisition_cost": {
            "total_preflights": total_preflights,
            "total_real_executions": total_real_execs,
            "wall_clock_s": round(wall_s, 2),
            "reps_per_pair": args.reps,
            "timeout_s": args.timeout_s,
        },
        "files": {
            "paired_directions": str(anchors_path.relative_to(ROOT)),
            "collected_card_trees": str(cards_path.relative_to(ROOT)),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE in {wall_s:.1f}s | anchors={len(anchors_out)}, pairs={total_pairs}, "
          f"det={total_det}/{total_pairs} ({summary['determinate_rate']:.1%}), "
          f"real_execs={total_real_execs}, card_trees={len(card_trees_out)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
