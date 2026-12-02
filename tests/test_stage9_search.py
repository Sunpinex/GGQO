# -*- coding: utf-8 -*-
"""阶段 9 验收测试：联合连续搜索器、强解耦、小图穷举参照、宿主安全掩码与实机注入。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.costmodel import load_catalog_stats  # noqa: E402
from ggqo.estimator import evaluate_continuous_plan, evaluate_discrete_plan  # noqa: E402
from ggqo.representation import (  # noqa: E402
    ContinuousPlanState,
    DiscretePlan,
    JoinTreeNode,
    build_query_graph_from_file,
    encode_explain_plan,
    validate_discrete_plan,
)
from ggqo.search import (  # noqa: E402
    ExhaustiveSubgraphReference,
    JointPlanSearcher,
    PlanInjector,
    SearchConfig,
    StrongDecoupledSearcher,
    choose_parallel_by_stage7_rule,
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


def _load_assets():
    ev = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    cap = json.loads(CAP_MASK_PATH.read_text(encoding="utf-8"))
    cat = load_catalog_stats(CATALOG_PATH)
    bs = json.loads(BASE_SCANS_PATH.read_text(encoding="utf-8"))["queries"]
    cm, est, _ = load_stage9_models(HW_PATH, RESIDUAL_PATH, CARD_PATH, use_residual=True)
    return ev, cap, cat, bs, cm, est


def _load_cpu_refs():
    plans, digests = {}, {}
    for line in CPU_REF_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            qk = f"{r['query']['bench']}:{int(r['query']['id'])}"
            plans[qk] = r["actual"]["plan"]
            digests[qk] = (int(r["result"]["n"]), int(r["result"]["hash"]))
    return plans, digests


def _topo_sig(node: JoinTreeNode):
    if node.is_leaf:
        return node.aliases[0]
    return (_topo_sig(node.outer), _topo_sig(node.inner))


def test_stage9_bridge_direction_parity_index_fanout_and_cache_mask() -> None:
    ev, cap, cat, bs, cm, est = _load_assets()
    g5 = build_query_graph_from_file(
        ROOT / ev["queries"]["tpch:5"]["sql"],
        bench="tpch",
        query_id="5",
        catalog_stats=cat,
        scan_rows={a: v["plan_rows"] for a, v in bs["tpch:5"].items()},
        scan_widths={a: v["width"] for a, v in bs["tpch:5"].items()},
        capability_mask=cap,
    )
    # 1. evaluate_continuous_plan(hard=True) 与 evaluate_discrete_plan 在正负方向下精确一致（无双翻转）
    for dir_val in (-1.5, +1.5):
        st = ContinuousPlanState(g5)
        with torch.no_grad():
            st.edge_logits.copy_(torch.linspace(-0.4, 0.4, st.m))
            st.scan_device_logits.fill_(1.5)
            st.join_device_logits.fill_(1.5)
            st.join_direction_logits.fill_(dir_val)
        h = evaluate_continuous_plan(g5, st, est, cm, hard=True)
        d = evaluate_discrete_plan(g5, h["discrete_plan"], est, cm)
        assert abs(float(h["total_ms"].item()) - d["total_ms"]) < 1e-3

    # 2. residency_cache_mask 默认置零（避免幻觉缓存加速），仅开放表允许 cached
    st_no = ContinuousPlanState(g5)
    with torch.no_grad():
        st_no.residency_logits.fill_(5.0)
    assert float(st_no.relaxed()["residency_r"].sum().item()) == 0.0
    assert all(v == "host" for v in st_no.decode().residency.values())

    g5_c = build_query_graph_from_file(
        ROOT / ev["queries"]["tpch:5"]["sql"],
        bench="tpch",
        query_id="5",
        catalog_stats=cat,
        scan_rows={a: v["plan_rows"] for a, v in bs["tpch:5"].items()},
        scan_widths={a: v["width"] for a, v in bs["tpch:5"].items()},
        capability_mask=cap,
        cache_available_tables={"nation"},
    )
    st_c = ContinuousPlanState(g5_c)
    with torch.no_grad():
        st_c.residency_logits.fill_(5.0)
    assert st_c.decode().residency["nation"] == "cached"
    assert st_c.decode().residency["lineitem"] == "host"

    # 3. 索引目录回表扇出：唯一主键 title.id == 1.0；复合键前导列 store_sales.ss_item_sk > 50
    g12 = build_query_graph_from_file(
        ROOT / ev["queries"]["job:12"]["sql"],
        bench="job",
        query_id="12",
        catalog_stats=cat,
        scan_rows={a: v["plan_rows"] for a, v in bs["job:12"].items()},
        scan_widths={a: v["width"] for a, v in bs["job:12"].items()},
        capability_mask=cap,
    )
    t_idx = g12.alias_index("t")
    mk_idx = g12.alias_index("mk")
    assert g12.inner_leaf_index_fanout([mk_idx], t_idx) == 1.0
    assert g12.inner_leaf_index_fanout([t_idx], mk_idx) is None

    g25 = build_query_graph_from_file(
        ROOT / ev["queries"]["tpcds:25"]["sql"],
        bench="tpcds",
        query_id="25",
        catalog_stats=cat,
        scan_rows={a: v["plan_rows"] for a, v in bs["tpcds:25"].items()},
        scan_widths={a: v["width"] for a, v in bs["tpcds:25"].items()},
        capability_mask=cap,
    )
    ss_idx = g25.alias_index("store_sales")
    it_idx = g25.alias_index("item")
    fan = g25.inner_leaf_index_fanout([it_idx], ss_idx)
    assert fan is not None and fan > 50.0


def test_stage9_host_masks_block_toast_outer_and_parallel_merge_inner() -> None:
    ev, cap, cat, bs, _, _ = _load_assets()
    # 1. TOAST 禁 GPU 表（mi）不可作为 GpuJoin 外侧
    g66 = build_query_graph_from_file(
        ROOT / ev["queries"]["job:66"]["sql"],
        bench="job",
        query_id="66",
        catalog_stats=cat,
        scan_rows={a: v["plan_rows"] for a, v in bs["job:66"].items()},
        scan_widths={a: v["width"] for a, v in bs["job:66"].items()},
        capability_mask=cap,
    )
    mi_idx = g66.alias_index("mi")
    it1_idx = g66.alias_index("it1")
    bad_join = JoinTreeNode(
        aliases=("it1", "mi"),
        device="gpu",
        outer=JoinTreeNode(aliases=("mi",), device="cpu", rel_idx=mi_idx),
        inner=JoinTreeNode(aliases=("it1",), device="cpu", rel_idx=it1_idx),
        algorithm="hash",
        predicates=("mi.info_type_id = it1.id",),
    )
    dp_bad = DiscretePlan(root=bad_join, preagg_device="cpu", workers=0, residency={a: "host" for a in g66.relations})
    probs = validate_discrete_plan(g66, dp_bad)
    assert any("gpu-join-on-toast-cpu-outer" in p for p in probs)

    # 2. w=2 时并行 GpuJoin 内侧不可嵌套 CPU Merge Join
    g10 = build_query_graph_from_file(
        ROOT / ev["queries"]["tpch:10"]["sql"],
        bench="tpch",
        query_id="10",
        catalog_stats=cat,
        scan_rows={a: v["plan_rows"] for a, v in bs["tpch:10"].items()},
        scan_widths={a: v["width"] for a, v in bs["tpch:10"].items()},
        capability_mask=cap,
    )
    sub_mrg = JoinTreeNode(
        aliases=("customer", "orders"),
        device="cpu",
        outer=JoinTreeNode(aliases=("orders",), device="cpu", rel_idx=g10.alias_index("orders")),
        inner=JoinTreeNode(aliases=("customer",), device="cpu", rel_idx=g10.alias_index("customer")),
        algorithm="merge",
        predicates=("c_custkey = o_custkey",),
    )
    top_gpu = JoinTreeNode(
        aliases=("customer", "lineitem", "orders"),
        device="gpu",
        outer=JoinTreeNode(aliases=("lineitem",), device="gpu", rel_idx=g10.alias_index("lineitem")),
        inner=sub_mrg,
        algorithm="hash",
        predicates=("l_orderkey = o_orderkey",),
    )
    dp_mrg = DiscretePlan(root=top_gpu, preagg_device="cpu", workers=2, residency={a: "host" for a in g10.relations})
    probs2 = validate_discrete_plan(g10, dp_mrg)
    assert any("parallel-gpu-join-unsafe-inner-subtree" in p for p in probs2)


def test_stage9_joint_strong_decoupled_and_exhaustive_reference() -> None:
    torch.set_num_threads(1)
    ev, cap, cat, bs, cm, est = _load_assets()
    cpu_plans, _ = _load_cpu_refs()
    searcher = JointPlanSearcher(cm, est)
    dec_searcher = StrongDecoupledSearcher(cm, est)
    exh = ExhaustiveSubgraphReference(cm, est, use_residual=True)

    # 1. 小子图穷举参照：tpch:12 与 tpcds:52 上联合搜索精确命中全局模型最优（regret == 1.0）
    for qk in ("tpch:12", "tpcds:52"):
        b, q = qk.split(":")
        g = build_query_graph_from_file(
            ROOT / ev["queries"][qk]["sql"],
            bench=b,
            query_id=q,
            catalog_stats=cat,
            scan_rows={a: v["plan_rows"] for a, v in bs[qk].items()},
            scan_widths={a: v["width"] for a, v in bs[qk].items()},
            capability_mask=cap,
        )
        with torch.no_grad():
            cc = est.predict_all_connected_subsets(g)
        exh_res = exh.solve(g, workers=0, max_n=4, card_cache=cc)
        j_out = searcher.search(
            g, config=SearchConfig(restarts=3, steps_per_restart=30, local_refine_max_steps=25, workers=0), card_cache=cc,
        )
        assert j_out.best.plan.legal and j_out.best.memory_check["safe"]
        assert j_out.best.total_ms <= exh_res["best"].total_ms * 1.001

    # 2. 强解耦严格保持纯 CPU 树结构不变；并行度规则可正常择优
    g12 = build_query_graph_from_file(
        ROOT / ev["queries"]["tpch:12"]["sql"],
        bench="tpch",
        query_id="12",
        catalog_stats=cat,
        scan_rows={a: v["plan_rows"] for a, v in bs["tpch:12"].items()},
        scan_widths={a: v["width"] for a, v in bs["tpch:12"].items()},
        capability_mask=cap,
    )
    cpu12 = encode_explain_plan(g12, cpu_plans["tpch:12"])
    dec0 = dec_searcher.search(g12, cpu12, workers=0)
    dec2 = dec_searcher.search(g12, cpu12, workers=2)
    assert _topo_sig(dec0.best.plan.root) == _topo_sig(cpu12.root)
    assert _topo_sig(dec2.best.plan.root) == _topo_sig(cpu12.root)
    w_chosen, chosen_out = choose_parallel_by_stage7_rule(dec0, dec2, theta=0.0)
    assert w_chosen in (0, 2) and chosen_out.best.plan.workers == w_chosen


def test_stage9_live_preflight_injection_and_toast_recovery_job78() -> None:
    torch.set_num_threads(1)
    env = load_env(ROOT / "configs" / "local.yaml")
    ev, cap, cat, bs, cm, est = _load_assets()
    _, cpu_digests = _load_cpu_refs()
    searcher = JointPlanSearcher(cm, est)
    injector = PlanInjector(env, HW_PATH, timeout_s=30)

    # 实机校验：普通查询 tpch:12 + 原生报 TOAST 错的 job:78 均应预检通过、零回退执行且摘要一致
    for qk in ("tpch:12", "job:78"):
        b, q = qk.split(":")
        sql = (ROOT / ev["queries"][qk]["sql"]).read_text(encoding="utf-8").strip().rstrip(";")
        g = build_query_graph_from_file(
            ROOT / ev["queries"][qk]["sql"],
            bench=b,
            query_id=q,
            catalog_stats=cat,
            scan_rows={a: v["plan_rows"] for a, v in bs[qk].items()},
            scan_widths={a: v["width"] for a, v in bs[qk].items()},
            capability_mask=cap,
        )
        out = searcher.search(
            g, config=SearchConfig(restarts=3, steps_per_restart=25, local_refine_max_steps=20, workers=2),
        )
        pf = injector.preflight_candidates(b, sql, out.candidates)
        assert pf["ok"], f"Preflight failed on {qk}: {pf['attempts']}"
        ex = injector.execute_once(b, sql, pf, allow_fallback=False)
        assert ex["status"] == "ok" and not ex["fallback_used"]
        assert ex["placement_match"] or ex["short_circuit_only"]
        dig = injector.verify_digest(b, sql, ex["gucs_used"], cpu_digests.get(qk))
        assert dig["digest_match"], f"Digest mismatch on {qk}: {dig}"


def test_stage9_fast_path_parity_and_latency() -> None:
    """回归校验：纯浮点离散求值与连续硬求值精度对齐（< 1e-3 ms），且向量化单线程搜索保持高吞吐。"""
    import time
    from ggqo.estimator import evaluate_continuous_plan, evaluate_discrete_plan
    from ggqo.representation import ContinuousPlanState

    torch.set_num_threads(1)
    ev, cap, cat, bs, cm, est = _load_assets()
    for qk in ("tpch:5", "job:78"):
        b, q = qk.split(":")
        g = build_query_graph_from_file(
            ROOT / ev["queries"][qk]["sql"],
            bench=b,
            query_id=q,
            catalog_stats=cat,
            scan_rows={a: v["plan_rows"] for a, v in bs[qk].items()},
            scan_widths={a: v["width"] for a, v in bs[qk].items()},
            capability_mask=cap,
        )
        st = ContinuousPlanState(g)
        for w in (0, 2):
            with torch.no_grad():
                c_res = evaluate_continuous_plan(
                    g, st, est, cm, hard=True, use_residual=True, workers_override=w,
                )
                d_res = evaluate_discrete_plan(
                    g, c_res["discrete_plan"], est, cm, use_residual=True,
                )
            diff = abs(float(c_res["total_ms"].item()) - float(d_res["total_ms"]))
            assert diff < 1e-3, f"Parity mismatch on {qk} w={w}: diff={diff}"

    # 6 表有环查询 tpch:5 在标准预算（4 起点 × 35 步）下应稳定在 2.5s 以内完成
    g5 = build_query_graph_from_file(
        ROOT / ev["queries"]["tpch:5"]["sql"],
        bench="tpch",
        query_id="5",
        catalog_stats=cat,
        scan_rows={a: v["plan_rows"] for a, v in bs["tpch:5"].items()},
        scan_widths={a: v["width"] for a, v in bs["tpch:5"].items()},
        capability_mask=cap,
    )
    searcher = JointPlanSearcher(cm, est)
    cfg = SearchConfig(restarts=4, steps_per_restart=35, local_refine_max_steps=30, workers=0, seed=42)
    t0 = time.perf_counter()
    out = searcher.search(g5, config=cfg)
    elapsed_s = time.perf_counter() - t0
    assert out.best.plan.legal and out.best.memory_check["safe"]
    assert elapsed_s < 2.5, f"Search regression on tpch:5: {elapsed_s:.2f}s >= 2.5s"
