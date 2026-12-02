#!/usr/bin/env python3
"""阶段 8 单元测试与集成测试：联合连续表示、合法解码、能力掩码与可微基数估计器。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.costmodel import GreyBoxHeteroCostModel, load_catalog_stats, load_hardware_config  # noqa: E402
from ggqo.db import explain_json  # noqa: E402
from ggqo.estimator import (  # noqa: E402
    DiffCardinalityEstimator,
    decompose_plan_gradients,
    evaluate_continuous_plan,
)
from ggqo.plan import logical_plan, placement_mismatches, summarize, target_device_map  # noqa: E402
from ggqo.representation import (  # noqa: E402
    ContinuousPlanState,
    DecodeLimits,
    QueryGraph,
    Solution,
    build_query_graph_from_file,
    check_decode_limits,
    decode,
    decode_binary_plan,
    discrete_plan_to_solution,
    encode_explain_plan,
    legal_perturbations,
    spanning_tree_count,
    spanning_tree_edge_marginals,
    worker_one_hot,
)

EVAL_PATH = ROOT / "configs" / "stage5_evaluation.json"
CAP_MASK_PATH = ROOT / "results" / "stage5" / "frozen" / "capability-mask.json"
CATALOG_PATH = ROOT / "configs" / "catalog_stats.json"
CPU_REF_PATH = ROOT / "results" / "stage5" / "frozen" / "cpu-reference.jsonl"


def _load_stage5_assets():
    ev = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    cap = json.loads(CAP_MASK_PATH.read_text(encoding="utf-8"))
    cat = load_catalog_stats(CATALOG_PATH)
    return ev, cap, cat


def test_step81_all_44_queries_build_connected_graphs_with_masks() -> None:
    ev, cap, cat = _load_stage5_assets()
    q44 = ev["cohorts"]["stage7_native_cost_competition"]
    assert len(q44) == 44
    for qk in q44:
        bench, qid = qk.split(":")
        g = build_query_graph_from_file(
            ROOT / ev["queries"][qk]["sql"],
            bench=bench,
            query_id=qid,
            catalog_stats=cat,
            capability_mask=cap,
        )
        assert g.is_connected(), f"{qk} should be connected after EC closure"
        ok_lim, probs, cands = check_decode_limits(g, DecodeLimits())
        assert ok_lim, f"{qk} exceeded limits: {probs}"
        assert cands >= 1

    # Verify TOAST mask on job:66 / job:78 and GPU preagg mask on job:12
    g66 = build_query_graph_from_file(
        ROOT / ev["queries"]["job:66"]["sql"], bench="job", query_id="66",
        catalog_stats=cat, capability_mask=cap,
    )
    assert "mi" in g66.cpu_only_aliases
    assert not g66.can_scan_on_gpu("mi")
    assert not g66.gpu_preaggregation_allowed

    # Verify EC closure inferred edges on job:109 and tpch:5
    g109 = build_query_graph_from_file(
        ROOT / ev["queries"]["job:109"]["sql"], bench="job", query_id="109",
        catalog_stats=cat, capability_mask=cap,
    )
    assert g109.edge_pred(g109.alias_index("mk"), g109.alias_index("ml")) is not None


def test_step81_masks_block_illegal_gpu_algo_toast_and_preagg() -> None:
    ev, cap, cat = _load_stage5_assets()
    g66 = build_query_graph_from_file(
        ROOT / ev["queries"]["job:66"]["sql"], bench="job", query_id="66",
        catalog_stats=cat, capability_mask=cap,
    )
    n = g66.n
    adj = np.ones((n, n), dtype=float)
    np.fill_diagonal(adj, 0.0)
    sol = Solution(
        adjacency=adj,
        device=np.ones(n),                              # requests GPU for all incl. mi (TOAST!)
        algo_gpu=np.tile([0.0, 1.0], (n, 1)),           # requests illegal GPU nestloop
        algo_cpu=np.tile([1.0, 0.0, 0.0], (n, 1)),
        direction=np.full(n, -1.0),
        residency=np.full(n, -1.0),
        parallel=worker_one_hot(2),
        preagg_device=1.0,                              # requests GPU preagg (blocked by mask)
    )
    # Without enforcing masks, validator must explicitly flag all violations
    dp_raw = decode_binary_plan(g66, sol, tree_style="bushy", enforce_masks=False)
    assert not dp_raw.legal
    assert any("toast-gpu-scan-blocked:mi" in p for p in dp_raw.problems)
    assert any("unsupported-algorithm:gpu:nestloop" in p for p in dp_raw.problems)
    assert any("gpu-preagg-blocked-by-capability-mask" in p for p in dp_raw.problems)

    # With enforce_masks=True, decoder projects onto legal host-executable plan
    dp_safe = decode_binary_plan(g66, sol, tree_style="bushy", enforce_masks=True)
    assert dp_safe.legal, dp_safe.problems
    tp = dp_safe.to_target_plan()
    scan_mi = next(o for o in tp["operators"] if o["kind"] == "scan" and o["aliases"] == ["mi"])
    assert scan_mi["device"] == "cpu"
    preagg = next(o for o in tp["operators"] if o["kind"] == "preagg")
    assert preagg["device"] == "cpu"


def test_step81_decode_limits_reject_oversized_graph() -> None:
    # Complete graph K_13 exceeds both max_relations=12 and max_candidates=100000
    n = 13
    rels = [f"r{i}" for i in range(n)]
    preds = {(i, j): f"r{i}.k = r{j}.k" for i in range(n) for j in range(i + 1, n)}
    g = QueryGraph(rels, preds)
    ok, probs, cands = check_decode_limits(g, DecodeLimits(max_relations=12, max_candidates=100000))
    assert not ok
    assert any(p.startswith("relation-cap:") for p in probs)
    assert any(p.startswith("candidate-cap:") for p in probs)
    assert spanning_tree_count(g) > 100000


def test_step81_29_cohort_cpu_ref_lossless_codec_and_single_table() -> None:
    ev, cap, cat = _load_stage5_assets()
    q29 = ev["cohorts"]["stage9_stage11_forced_injection"]
    cpu_by_q = {}
    with CPU_REF_PATH.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                cpu_by_q[f"{r['query']['bench']}:{int(r['query']['id'])}"] = r

    for qk in q29:
        bench, qid = qk.split(":")
        g = build_query_graph_from_file(
            ROOT / ev["queries"][qk]["sql"], bench=bench, query_id=qid,
            catalog_stats=cat, capability_mask=cap,
        )
        dp = encode_explain_plan(g, cpu_by_q[qk]["actual"]["plan"])
        assert dp.legal, f"{qk}: {dp.problems}"
        sol = discrete_plan_to_solution(g, dp)
        dp2 = decode_binary_plan(g, sol, tree_style="bushy", enforce_masks=True)
        assert dp2.legal, f"{qk}: {dp2.problems}"
        assert dp2.to_target_plan() == dp.to_target_plan(), f"Roundtrip mismatch on {qk}"
        dm, _ = dp2.to_device_map()
        assert dm

    # Single-table tpch:1 also works through legacy decode()
    g1 = build_query_graph_from_file(
        ROOT / ev["queries"]["tpch:1"]["sql"], bench="tpch", query_id="1",
        catalog_stats=cat, capability_mask=cap,
    )
    sol1 = Solution(
        adjacency=np.zeros((1, 1)),
        device=np.array([1.0]),
        algo_gpu=np.array([[1.0, 0.0]]),
        algo_cpu=np.array([[1.0, 0.0, 0.0]]),
        direction=np.array([-1.0]),
        residency=np.array([-1.0]),
        parallel=worker_one_hot(0),
        preagg_device=1.0,
    )
    dec1 = decode(g1, sol1)
    assert dec1["legal"] and dec1["target_plan"] is not None


def test_step81_live_pg_explain_matches_decoded_plans() -> None:
    env = load_env(ROOT / "configs" / "local.yaml")
    ev, cap, cat = _load_stage5_assets()
    cpu_by_q = {}
    with CPU_REF_PATH.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                cpu_by_q[f"{r['query']['bench']}:{int(r['query']['id'])}"] = r

    for qk in ("tpch:1", "tpch:12", "tpcds:52", "job:12", "job:66"):
        bench, qid = qk.split(":")
        g = build_query_graph_from_file(
            ROOT / ev["queries"][qk]["sql"], bench=bench, query_id=qid,
            catalog_stats=cat, capability_mask=cap,
        )
        dp = encode_explain_plan(g, cpu_by_q[qk]["actual"]["plan"])
        sol = discrete_plan_to_solution(g, dp)
        tp = decode_binary_plan(g, sol, tree_style="bushy", enforce_masks=True).to_target_plan()
        dm, norm = target_device_map(tp, exact_join_order=True, hard_prune=True)
        sql = (ROOT / ev["queries"][qk]["sql"]).read_text(encoding="utf-8").strip().rstrip(";")
        gucs = [
            "SET jit = off",
            "SET pg_strom.enabled = on",
            "SET pg_strom.cpu_fallback = off",
            "SET pg_strom.cost_adapter = off",
            f"SET max_parallel_workers_per_gather = {tp['workers']}",
            "SET pg_strom.device_map_exact_join_order = on",
            "SET pg_strom.device_map_hard_prune = on",
            f"SET pg_strom.device_map = '{dm}'",
        ]
        if tp["workers"] > 0:
            gucs += [
                "SET parallel_setup_cost = 0",
                "SET parallel_tuple_cost = 0",
                "SET min_parallel_table_scan_size = 0",
                "SET min_parallel_index_scan_size = 0",
                f"SET pg_strom.device_map_workers = {tp['workers']}",
            ]
        plan, res = explain_json(env, bench, sql, gucs, analyze=False)
        assert res.rc == 0
        root_p = plan["Plan"] if "Plan" in plan else plan
        mm = placement_mismatches(norm, logical_plan(root_p), summarize(root_p), planned=True)
        assert not mm, f"Live EXPLAIN mismatch on {qk}: {mm}"


def test_step82_matrix_tree_marginals_invariants_and_grad() -> None:
    # Triangle K_3 + tail edge (bridge): 4 nodes, 4 edges
    edges = [(0, 1), (0, 2), (1, 2), (2, 3)]
    logits = torch.tensor([0.2, -0.3, 0.5, 0.0], dtype=torch.float64, requires_grad=True)
    probs = spanning_tree_edge_marginals(4, edges, logits, temperature=1.0)
    # Sum of spanning tree edge marginals must equal n - 1 = 3.0
    assert torch.isclose(probs.sum(), torch.tensor(3.0, dtype=torch.float64), atol=1e-6)
    # Bridge edge (2, 3) is in every spanning tree => prob == 1.0
    assert torch.isclose(probs[3], torch.tensor(1.0, dtype=torch.float64), atol=1e-6)
    # Cycle edges strictly inside (0, 1) and monotone w.r.t. own logit
    assert (probs[:3] > 0.0).all() and (probs[:3] < 1.0).all()
    probs[0].backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0].item() > 0.05
    assert logits.grad[1].item() < 0.0 and logits.grad[2].item() < 0.0


def test_step82_continuous_plan_state_masks_mixture_and_roundtrip() -> None:
    ev, cap, cat = _load_stage5_assets()
    g66 = build_query_graph_from_file(
        ROOT / ev["queries"]["job:66"]["sql"], bench="job", query_id="66",
        catalog_stats=cat, capability_mask=cap,
    )
    state = ContinuousPlanState(g66)
    with torch.no_grad():
        state.scan_device_logits.fill_(5.0)
        state.join_device_logits.fill_(10.0)   # push join_q -> ~1.0 (GPU)
        state.join_algo_cpu_logits[:, 1] = 8.0 # prefer merge on CPU
        state.preagg_device_logit.fill_(5.0)

    rel = state.relaxed(temperature=1.0)
    # Sum of edge marginals == n - 1
    assert abs(float(rel["edge_probs"].sum().item()) - (g66.n - 1)) < 1e-4
    # TOAST mi scan_q and blocked preagg_q must be exact 0.0
    mi_idx = g66.alias_index("mi")
    assert rel["scan_q"][mi_idx].item() == 0.0
    assert rel["preagg_q"].item() == 0.0
    # Device-gated mixture: sums to 1 and merge prob vanishes when join_q -> 1
    mix = rel["algo_mixture"]
    assert torch.allclose(mix.sum(dim=-1), torch.ones(g66.n - 1), atol=1e-5)
    assert (mix[:, 1] < 1e-3).all()  # merge prob near 0 on GPU
    assert (mix[:, 0] > 0.999).all() # hash prob near 1 on GPU

    # Straight-Through edge mask gives exact finite gradient to edge_logits
    loss = (rel["st_edge_mask"] * torch.arange(1, state.m + 1, dtype=torch.float32)).sum()
    loss.backward()
    assert state.edge_logits.grad is not None
    assert torch.isfinite(state.edge_logits.grad).all()
    assert state.edge_logits.grad.abs().sum().item() > 1e-4

    # Roundtrip from real cpu-reference plans through ContinuousPlanState
    cpu_by_q = {}
    with CPU_REF_PATH.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                cpu_by_q[f"{r['query']['bench']}:{int(r['query']['id'])}"] = r
    for qk in ("tpch:1", "tpch:5", "job:12", "job:66", "tpcds:17"):
        bench, qid = qk.split(":")
        g = build_query_graph_from_file(
            ROOT / ev["queries"][qk]["sql"], bench=bench, query_id=qid,
            catalog_stats=cat, capability_mask=cap,
        )
        dp = encode_explain_plan(g, cpu_by_q[qk]["actual"]["plan"])
        st = ContinuousPlanState.from_discrete_plan(g, dp)
        dp_dec = st.decode(tree_style="bushy", enforce_masks=True)
        assert dp_dec.legal, f"{qk}: {dp_dec.problems}"
        assert dp_dec.to_target_plan() == dp.to_target_plan()


def test_step82_legal_perturbations_all_blocks_valid() -> None:
    ev, cap, cat = _load_stage5_assets()
    g5 = build_query_graph_from_file(
        ROOT / ev["queries"]["tpch:5"]["sql"], bench="tpch", query_id="5",
        catalog_stats=cat, capability_mask=cap,
    )
    cpu_by_q = {}
    with CPU_REF_PATH.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                cpu_by_q[f"{r['query']['bench']}:{int(r['query']['id'])}"] = r
    dp = encode_explain_plan(g5, cpu_by_q["tpch:5"]["actual"]["plan"])
    pert = legal_perturbations(g5, dp)
    blocks = {x["block"] for x in pert["neighbors"]}
    assert {"device_flip", "join_move", "residency_flip", "parallel_flip"} <= blocks
    assert pert["device_coverage"] > 0.0
    assert all(x["plan"].legal for x in pert["neighbors"])


def test_step83_and_84_cardinality_estimator_checkpoint_and_grad_decomposition() -> None:
    ckpt_path = ROOT / "configs" / "stage8_cardinality.pt"
    base_scans_path = ROOT / "configs" / "stage8_base_scans.json"
    hw_path = ROOT / "configs" / "hardware_config.json"
    assert ckpt_path.exists() and base_scans_path.exists()

    est, meta = DiffCardinalityEstimator.load_checkpoint(ckpt_path)
    # Verify val holdout Q-Error strongly beats PG native Plan Rows (Stage 8 v2 NDV anchor + dev+cal)
    assert meta["val_eval"]["model"]["median"] < 3.0
    assert meta["val_eval"]["model"]["p90"] < 50.0
    assert meta["val_eval"]["model"]["median"] < meta["val_eval"]["pg_native"]["median"] * 0.02

    ev, cap, cat = _load_stage5_assets()
    base_scans = json.loads(base_scans_path.read_text(encoding="utf-8"))["queries"]
    res_ckpt_path = ROOT / "configs" / "stage6_residual.pt"
    assert res_ckpt_path.exists()
    cm = GreyBoxHeteroCostModel(load_hardware_config(hw_path), use_residual=True)
    res_ckpt = torch.load(res_ckpt_path, map_location="cpu", weights_only=False)
    cm.load_state_dict(res_ckpt["state_dict"])
    cm.eval()

    # Regression guard: tpch:5 many-to-many join on nationkey must NOT collapse to O(10^2) rows
    g5 = build_query_graph_from_file(
        ROOT / ev["queries"]["tpch:5"]["sql"],
        bench="tpch",
        query_id="5",
        catalog_stats=cat,
        scan_rows={a: v["plan_rows"] for a, v in base_scans["tpch:5"].items()},
        scan_widths={a: v["width"] for a, v in base_scans["tpch:5"].items()},
        capability_mask=cap,
    )
    preds5 = est.predict_all_connected_subsets(g5)
    assert preds5[("customer", "nation", "region", "supplier")] > 100_000.0
    assert preds5[("customer", "supplier")] > 1_000_000.0

    # Verify Stage 6 residual MLP is active, non-saturated, and cleanly toggleable
    st5 = ContinuousPlanState(g5)
    with torch.no_grad():
        st5.scan_device_logits.fill_(1.0)
        st5.join_device_logits.fill_(1.0)
    h5_res = evaluate_continuous_plan(g5, st5, est, cm, temperature=1.0, hard=True, use_residual=True)
    h5_white = evaluate_continuous_plan(g5, st5, est, cm, temperature=1.0, hard=True, use_residual=False)
    d5 = abs(float(h5_res["residual_delta"].item()))
    assert 1e-4 < d5 < 0.299, f"Expected non-zero non-saturated residual_delta, got {d5}"
    assert float(h5_white["residual_delta"].item()) == 0.0
    assert torch.isclose(h5_white["total_ms"], h5_white["white_ms"])

    # Check cyclic query (job:12): card & cost gradients strictly flow through estimator via edge_logits
    g12 = build_query_graph_from_file(
        ROOT / ev["queries"]["job:12"]["sql"],
        bench="job",
        query_id="12",
        catalog_stats=cat,
        scan_rows={a: v["plan_rows"] for a, v in base_scans["job:12"].items()},
        scan_widths={a: v["width"] for a, v in base_scans["job:12"].items()},
        capability_mask=cap,
    )
    # Connected subset DP returns positive cardinalities for all connected subsets |S|>=2
    subsets = est.predict_all_connected_subsets(g12)
    assert len(subsets) >= g12.n - 1
    assert tuple(sorted(g12.relations)) in subsets
    assert all(v >= 1.0 and np.isfinite(v) for v in subsets.values())

    state = ContinuousPlanState(g12)
    with torch.no_grad():
        state.edge_logits.copy_(torch.linspace(-0.2, 0.2, state.m))
        state.scan_device_logits.fill_(0.2)
        state.join_device_logits.fill_(0.2)

    dec = decompose_plan_gradients(g12, state, est, cm, temperature=1.0)
    assert dec["all_finite"]
    assert dec["card_wrt_edge_l2"] > 1e-8
    assert dec["edge_direct_l2"] == 0.0
    assert dec["edge_via_estimator_l2"] > 1e-8
    assert dec["breakdown"]["scan_device_logits"]["direct_l2"] > 0.0
    assert dec["breakdown"]["join_device_logits"]["direct_l2"] > 0.0
    assert dec["breakdown"]["join_direction_logits"]["direct_l2"] > 0.0

    hard = evaluate_continuous_plan(g12, state, est, cm, temperature=1.0, hard=True)
    assert hard["discrete_plan"].legal
    assert hard["discrete_memory_check"]["safe"]


def test_step85_host_card_estimates_guc_zero_regression_and_override() -> None:
    env = load_env(ROOT / "configs" / "local.yaml")
    ev, cap, cat = _load_stage5_assets()
    base_scans = json.loads((ROOT / "configs" / "stage8_base_scans.json").read_text(encoding="utf-8"))["queries"]
    est, _ = DiffCardinalityEstimator.load_checkpoint(ROOT / "configs" / "stage8_cardinality.pt")

    sql = (ROOT / ev["queries"]["job:12"]["sql"]).read_text(encoding="utf-8").strip().rstrip(";")
    base = [
        "SET jit = off",
        "SET pg_strom.enabled = on",
        "SET pg_strom.cpu_fallback = off",
        "SET max_parallel_workers_per_gather = 0",
        "SET pg_strom.cost_adapter = model",
        f"SET pg_strom.cost_model_config = '{ROOT / 'configs' / 'hardware_config.json'}'",
    ]
    # Empty card_estimates matches default unset behavior bit-for-bit
    p_def, r_def = explain_json(env, "job", sql, base, analyze=False)
    p_emp, r_emp = explain_json(env, "job", sql, base + ["SET pg_strom.card_estimates = ''"], analyze=False)
    assert r_def.rc == 0 and r_emp.rc == 0
    assert summarize(p_def["Plan"])["plan_sha256"] == summarize(p_emp["Plan"])["plan_sha256"]

    # Non-empty Stage 8 card_estimates fires GGQO card_override notices and changes join Plan Rows
    g12 = build_query_graph_from_file(
        ROOT / ev["queries"]["job:12"]["sql"], bench="job", query_id="12",
        catalog_stats=cat,
        scan_rows={a: v["plan_rows"] for a, v in base_scans["job:12"].items()},
        scan_widths={a: v["width"] for a, v in base_scans["job:12"].items()},
        capability_mask=cap,
    )
    subsets = est.predict_all_connected_subsets(g12)
    card_str = ";".join(f"{','.join(k)}={v:.2f}" for k, v in sorted(subsets.items()))
    p_ov, r_ov = explain_json(
        env, "job", sql,
        base + ["SET pg_strom.cost_adapter_audit = on", f"SET pg_strom.card_estimates = '{card_str}'"],
        analyze=False,
    )
    assert r_ov.rc == 0
    ov_lines = [l for l in r_ov.err.splitlines() if "GGQO card_override" in l]
    assert len(ov_lines) >= g12.n - 1
    assert "GGQO cost_adapter fallback" not in r_ov.err
