#!/usr/bin/env python3
"""阶段 9 分维度实机先导核验（严格对齐《实验设计》§11.3 阶段 9 第 1–5 步）。

依次验证：
  9.1 固定结构与数据策略，仅优化设备变量（tpch:12, job:12）；
  9.2 开放驻留缓存掩码与 Pinned 阈值耦合（区分稳态与离线缓存预建口径，tpch:12）；
  9.3 开放连接结构、方向、算法、峰值显存与 TOAST 掩码（tpch:5, job:66, job:78）；
  9.4 融合候选计费不重复校验与实机 fusion_map 核对（tpch:5, job:12）；
  9.5 小子图穷举参照（n <= 4 共 7 条）的模型遗憾度、松弛–离散间隙与实测执行遗憾度。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.costmodel import load_catalog_stats  # noqa: E402
from ggqo.estimator import evaluate_discrete_plan  # noqa: E402
from ggqo.representation import (  # noqa: E402
    DiscretePlan,
    _clone_tree,
    build_query_graph_from_file,
    encode_explain_plan,
)
from ggqo.search import (  # noqa: E402
    ExhaustiveSubgraphReference,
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


def _load_cpu_refs() -> tuple[dict[str, dict], dict[str, tuple[int, int]]]:
    plans: dict[str, dict] = {}
    digests: dict[str, tuple[int, int]] = {}
    for line in CPU_REF_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        qk = f"{r['query']['bench']}:{int(r['query']['id'])}"
        plans[qk] = r["actual"]["plan"]
        digests[qk] = (int(r["result"]["n"]), int(r["result"]["hash"]))
    return plans, digests


def _load_graph(
    qk: str,
    ev: dict,
    cat: dict,
    cap: dict,
    bscan: dict,
    *,
    cache_tables: frozenset[str] = frozenset(),
):
    info = ev["queries"][qk]
    b, q = qk.split(":")
    sc = bscan[qk]
    g = build_query_graph_from_file(
        ROOT / info["sql"],
        bench=b,
        query_id=q,
        catalog_stats=cat,
        scan_rows={a: v["plan_rows"] for a, v in sc.items()},
        scan_widths={a: v["width"] for a, v in sc.items()},
        capability_mask=cap,
        cache_available_tables=cache_tables,
    )
    sql = (ROOT / info["sql"]).read_text(encoding="utf-8").strip().rstrip(";")
    return g, b, sql


def _join_topology_sig(node) -> Any:
    if node.is_leaf:
        return node.aliases[0]
    return (_join_topology_sig(node.outer), _join_topology_sig(node.inner))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output directory under results_local/stage9/")
    ap.add_argument("--timeout-s", type=int, default=30)
    args = ap.parse_args()

    torch.set_num_threads(1)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = load_env(ROOT / "configs" / "local.yaml")
    ev = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    cap = json.loads(CAP_MASK_PATH.read_text(encoding="utf-8"))
    cat = load_catalog_stats(CATALOG_PATH)
    bscan = json.loads(BASE_SCANS_PATH.read_text(encoding="utf-8"))["queries"]
    cpu_plans, cpu_digests = _load_cpu_refs()

    cm, est, _ = load_stage9_models(HW_PATH, RESIDUAL_PATH, CARD_PATH, use_residual=True)
    searcher = JointPlanSearcher(cm, est)
    exh = ExhaustiveSubgraphReference(cm, est, use_residual=True)
    injector = PlanInjector(env, HW_PATH, timeout_s=args.timeout_s)

    report: dict[str, Any] = {"schema": "ggqo.stage9.step-verification.v1"}

    # --- 9.1: 仅优化设备变量（固定纯 CPU 连接结构与驻留）---
    print("=== Step 9.1: Device-only optimization on fixed CPU tree ===")
    step91 = []
    for qk in ("tpch:12", "job:12"):
        g, b, sql = _load_graph(qk, ev, cat, cap, bscan)
        cpu_dp = encode_explain_plan(g, cpu_plans[qk])
        cfg = SearchConfig(
            restarts=3, steps_per_restart=30, local_refine_max_steps=20,
            workers=0, active_blocks=frozenset({"device"}), include_left_deep_fallback=False,
        )
        out = searcher.search(g, init_plan=cpu_dp, config=cfg)
        topo_preserved = (_join_topology_sig(out.best.plan.root) == _join_topology_sig(cpu_dp.root))
        pf = injector.preflight_candidates(b, sql, out.candidates)
        ex = injector.execute_once(b, sql, pf, allow_fallback=False)
        dig = injector.verify_digest(b, sql, ex["gucs_used"], cpu_digests.get(qk)) if ex["status"] == "ok" else {"digest_match": False}
        rec = {
            "query_id": qk,
            "topo_preserved": topo_preserved,
            "model_ms": round(out.best.total_ms, 2),
            "search_ms": out.search_ms,
            "preflight_ok": pf["ok"],
            "exec_ms": ex.get("execution_ms"),
            "gpu_nodes": ex.get("gpu_nodes"),
            "placement_match": ex.get("placement_match"),
            "digest_match": dig["digest_match"],
            "device_map": pf["device_map"],
        }
        step91.append(rec)
        print(f"  {qk:8s} | topo_fixed={topo_preserved} model={rec['model_ms']:.1f}ms exec={rec['exec_ms']}ms gpu_nodes={rec['gpu_nodes']} match={rec['placement_match']} digest={rec['digest_match']}")
    report["step_9_1_device_only"] = step91

    # --- 9.2: 数据策略耦合（驻留缓存掩码 + Pinned 阈值）---
    print("\n=== Step 9.2: Data strategy coupling (residency mask + Pinned threshold) ===")
    g12_host, b12, sql12 = _load_graph("tpch:12", ev, cat, cap, bscan, cache_tables=frozenset())
    g12_cache, _, _ = _load_graph("tpch:12", ev, cat, cap, bscan, cache_tables=frozenset({"orders", "lineitem"}))
    cpu12 = encode_explain_plan(g12_host, cpu_plans["tpch:12"])
    cfg_host = SearchConfig(
        restarts=2, steps_per_restart=25, local_refine_max_steps=15,
        workers=0, active_blocks=frozenset({"device", "residency"}), include_left_deep_fallback=False,
    )
    out_host = searcher.search(g12_host, init_plan=cpu12, config=cfg_host)
    out_cache = searcher.search(g12_cache, init_plan=cpu12, config=cfg_host)

    # Pinned 阈值实机耦合验证（tpch:12 orders 构建侧 ~150 MiB，设 threshold=16 MiB 触发 Pinned 缓冲路径）
    cfg_pin = SearchConfig(
        restarts=3, steps_per_restart=25, local_refine_max_steps=20,
        workers=0, pinned_threshold_mib=16.0, active_blocks=frozenset({"device", "structure", "direction", "fusion"}),
    )
    out_pin = searcher.search(g12_host, config=cfg_pin)
    pf_pin = injector.preflight_candidates(b12, sql12, out_pin.candidates)
    ex_pin = injector.execute_once(b12, sql12, pf_pin, pinned_threshold_mib=16.0, allow_fallback=False)
    dig_pin = injector.verify_digest(b12, sql12, ex_pin["gucs_used"], cpu_digests.get("tpch:12")) if ex_pin["status"] == "ok" else {"digest_match": False}

    step92 = {
        "residency_coupling": {
            "host_only_residency": out_host.best.plan.residency,
            "host_only_model_ms": round(out_host.best.total_ms, 2),
            "cache_enabled_residency": out_cache.best.plan.residency,
            "cache_enabled_model_ms": round(out_cache.best.total_ms, 2),
            "steady_state_model_speedup": round(out_host.best.total_ms / max(out_cache.best.total_ms, 1e-6), 3),
            "note": "离线缓存预建成本单独核算，不计入稳态查询延迟；未配置 GPU-Cache 的表由 residency_cache_mask 硬锁定为 host。",
        },
        "pinned_coupling_tpch12": {
            "pinned_threshold_mib": 16.0,
            "model_ms": round(out_pin.best.total_ms, 2),
            "memory_check": out_pin.best.memory_check,
            "preflight_ok": pf_pin["ok"],
            "exec_ms": ex_pin.get("execution_ms"),
            "gpu_nodes": ex_pin.get("gpu_nodes"),
            "placement_match": ex_pin.get("placement_match"),
            "digest_match": dig_pin["digest_match"],
        },
    }
    print(f"  Residency: host_only={step92['residency_coupling']['host_only_model_ms']}ms {out_host.best.plan.residency} -> cache_enabled={step92['residency_coupling']['cache_enabled_model_ms']}ms {out_cache.best.plan.residency} (x{step92['residency_coupling']['steady_state_model_speedup']})")
    print(f"  Pinned 16MB on tpch:12: model={step92['pinned_coupling_tpch12']['model_ms']}ms exec={step92['pinned_coupling_tpch12']['exec_ms']}ms safe={out_pin.best.memory_check['safe']} pinned={out_pin.best.memory_check['pinned_details']} digest={dig_pin['digest_match']}")
    report["step_9_2_data_strategy"] = step92

    # --- 9.3: 开放结构、方向、算法、峰值显存与 TOAST 掩码 ---
    print("\n=== Step 9.3: Structure + Direction + Algo + Peak VRAM + TOAST mask ===")
    step93 = []
    for qk in ("tpch:5", "job:66", "job:78"):
        g, b, sql = _load_graph(qk, ev, cat, cap, bscan)
        cfg = SearchConfig(
            restarts=4, steps_per_restart=35, local_refine_max_steps=30,
            workers=0, active_blocks=frozenset({"device", "structure", "direction", "algo"}),
        )
        out = searcher.search(g, config=cfg)
        pf = injector.preflight_candidates(b, sql, out.candidates)
        ex = injector.execute_once(b, sql, pf, allow_fallback=False)
        dig = injector.verify_digest(b, sql, ex["gucs_used"], cpu_digests.get(qk)) if ex["status"] == "ok" else {"digest_match": False}
        toast_scans_cpu = all(
            node.device == "cpu"
            for node in out.best.plan.root.iter_postorder()
            if node.is_leaf and not g.can_scan_on_gpu(node.aliases[0])
        )
        rec = {
            "query_id": qk,
            "split": ev["queries"][qk]["split"],
            "search_ms": out.search_ms,
            "model_ms": round(out.best.total_ms, 2),
            "peak_vram_mib": round(out.best.peak_vram_mib, 1),
            "memory_safe": out.best.memory_check["safe"],
            "toast_scans_cpu": toast_scans_cpu,
            "preflight_ok": pf["ok"],
            "preflight_attempts": len(pf["attempts"]),
            "exec_status": ex["status"],
            "exec_ms": ex.get("execution_ms"),
            "gpu_nodes": ex.get("gpu_nodes"),
            "placement_match": ex.get("placement_match"),
            "short_circuit_only": ex.get("short_circuit_only", False),
            "digest_match": dig["digest_match"],
        }
        step93.append(rec)
        print(f"  {qk:8s} [{rec['split']}] | model={rec['model_ms']:7.1f}ms vram={rec['peak_vram_mib']:6.1f}MiB toast_cpu={toast_scans_cpu} pf={pf['ok']}({len(pf['attempts'])}) exec={rec['exec_ms']}ms gpu={rec['gpu_nodes']} digest={rec['digest_match']}")
    report["step_9_3_structure_vram_toast"] = step93

    # --- 9.4: 融合候选计费不重复校验与实机 fusion_map 核对 ---
    print("\n=== Step 9.4: Fusion billing non-duplication & live fusion_map ===")
    step94 = []
    for qk in ("tpch:5", "job:12"):
        g, b, sql = _load_graph(qk, ev, cat, cap, bscan)
        cfg = SearchConfig(restarts=3, steps_per_restart=30, local_refine_max_steps=20, workers=0)
        out = searcher.search(g, config=cfg)
        fused_dp = out.best.plan
        unfused_root = _clone_tree(fused_dp.root)
        for nd in unfused_root.iter_postorder():
            if not nd.is_leaf:
                nd.fused_with_outer = False
        unfused_dp = DiscretePlan(
            root=unfused_root, preagg_device=fused_dp.preagg_device,
            workers=fused_dp.workers, residency=dict(fused_dp.residency),
        )
        ev_f = evaluate_discrete_plan(g, fused_dp, est, cm, use_residual=True)
        ev_u = evaluate_discrete_plan(g, unfused_dp, est, cm, use_residual=True)
        pf = injector.preflight_candidates(b, sql, out.candidates)
        ex = injector.execute_once(b, sql, pf, allow_fallback=False)
        rec = {
            "query_id": qk,
            "fused_white_ms": round(ev_f["white_ms"], 3),
            "unfused_white_ms": round(ev_u["white_ms"], 3),
            "fused_xfer_ms": round(ev_f["xfer_ms"], 3),
            "unfused_xfer_ms": round(ev_u["xfer_ms"], 3),
            "fused_vram_mib": round(ev_f["peak_vram_mib"], 2),
            "unfused_vram_mib": round(ev_u["peak_vram_mib"], 2),
            "vram_no_duplication": abs(ev_f["peak_vram_mib"] - ev_u["peak_vram_mib"]) < 1e-4,
            "fused_saves_cost": ev_f["white_ms"] <= ev_u["white_ms"] + 1e-6,
            "live_fusion_groups": len(ex.get("fusion_groups", [])),
            "live_gpu_nodes": ex.get("gpu_nodes"),
        }
        step94.append(rec)
        print(f"  {qk:8s} | white fused={rec['fused_white_ms']}ms <= unfused={rec['unfused_white_ms']}ms | xfer {rec['fused_xfer_ms']} vs {rec['unfused_xfer_ms']} | vram_same={rec['vram_no_duplication']} | live_fusion_groups={rec['live_fusion_groups']}")
    report["step_9_4_fusion_billing"] = step94

    # --- 9.5: 小子图穷举参照（n <= 4）与松弛–离散间隙 ---
    print("\n=== Step 9.5: Exhaustive subgraph reference (n <= 4) & relaxation gap ===")
    q29 = ev["cohorts"]["stage9_stage11_forced_injection"]
    step95 = []
    for qk in q29:
        g, b, sql = _load_graph(qk, ev, cat, cap, bscan)
        if g.n > 4:
            continue
        with torch.no_grad():
            cc = est.predict_all_connected_subsets(g)
        exh_res = exh.solve(g, workers=0, max_n=4, card_cache=cc)
        cfg = SearchConfig(restarts=4, steps_per_restart=35, local_refine_max_steps=30, workers=0)
        j_out = searcher.search(g, config=cfg, card_cache=cc)

        pf_j = injector.preflight_candidates(b, sql, j_out.candidates)
        ex_j = injector.execute_once(b, sql, pf_j, allow_fallback=False)
        pf_e = injector.preflight_candidates(b, sql, [exh_res["best"]])
        ex_e = injector.execute_once(b, sql, pf_e, allow_fallback=False)
        dig_j = injector.verify_digest(b, sql, ex_j["gucs_used"], cpu_digests.get(qk)) if ex_j["status"] == "ok" else {"digest_match": False}

        model_regret = j_out.best.total_ms / max(exh_res["best"].total_ms, 1e-6)
        exec_regret = (
            (ex_j["execution_ms"] / max(ex_e["execution_ms"], 1e-6))
            if (ex_j["status"] == "ok" and ex_e["status"] == "ok")
            else None
        )
        rec = {
            "query_id": qk,
            "n_relations": g.n,
            "topologies": exh_res["topologies"],
            "exhaustive_legal_plans": exh_res["legal"],
            "exhaustive_model_ms": round(exh_res["best"].total_ms, 3),
            "joint_model_ms": round(j_out.best.total_ms, 3),
            "model_regret": round(model_regret, 5),
            "relaxation_gap": j_out.relaxation_gap,
            "local_refine_gain_pct": j_out.local_refine_gain_pct,
            "search_ms": j_out.search_ms,
            "exhaustive_exec_ms": ex_e.get("execution_ms"),
            "joint_exec_ms": ex_j.get("execution_ms"),
            "exec_regret": round(exec_regret, 4) if exec_regret is not None else None,
            "joint_digest_match": dig_j["digest_match"],
            "same_plan": j_out.best.signature == exh_res["best"].signature,
        }
        step95.append(rec)
        print(
            f"  {qk:8s} (n={g.n}, legal={exh_res['legal']:5d}) | "
            f"model joint={rec['joint_model_ms']:6.2f} vs exh={rec['exhaustive_model_ms']:6.2f} (regret={rec['model_regret']:.4f}, same={rec['same_plan']}) | "
            f"gap={rec['relaxation_gap']:+.4f} | exec joint={rec['joint_exec_ms']} vs exh={rec['exhaustive_exec_ms']} (regret={rec['exec_regret']})"
        )
    report["step_9_5_exhaustive_reference"] = step95

    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Step 9.1-9.5 verification summary to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
