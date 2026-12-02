#!/usr/bin/env python3
"""阶段 8 步骤 8.3：严格按 dev/val 隔离训练与验证基础 PyTorch 可微基数估计器。

输入：
  - results/stage5/frozen/cpu-reference.jsonl（58 条 dev/val 冻结纯 CPU 实测树，零接触 43 条 test）
  - configs/catalog_stats.json 与本机 PostgreSQL 普通 EXPLAIN 单表筛选估计（纯规划，不执行）
输出：
  - configs/stage8_base_scans.json（单表筛选 Plan Rows/Width 缓存）
  - configs/stage8_cardinality.pt（仅在 dev 上训练冻结的可微基数估计器权重）
  - --out 目录下的 summary.json（含 5 折交叉验证曲线与独立 val Q-Error 对照）
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.costmodel import load_catalog_stats, pg_parallel_divisor  # noqa: E402
from ggqo.db import explain_json  # noqa: E402
from ggqo.estimator import DiffCardinalityEstimator  # noqa: E402
from ggqo.plan import relset  # noqa: E402
from ggqo.representation import (  # noqa: E402
    build_query_graph_from_sql,
    encode_explain_plan,
    load_column_stats,
)

CPU_REF_PATH = ROOT / "results" / "stage5" / "frozen" / "cpu-reference.jsonl"
CAL_TREES_PATH = ROOT / "results_local" / "stage8" / "cal-cpu-trees.jsonl"
CAP_MASK_PATH = ROOT / "results" / "stage5" / "frozen" / "capability-mask.json"
CATALOG_PATH = ROOT / "configs" / "catalog_stats.json"
COL_STATS_PATH = ROOT / "configs" / "stage8_column_stats.json"
BASE_SCANS_PATH = ROOT / "configs" / "stage8_base_scans.json"
CKPT_PATH = ROOT / "configs" / "stage8_cardinality.pt"


def q_error(pred: float, actual: float) -> float:
    p = max(float(pred), 1.0)
    a = max(float(actual), 1.0)
    return max(p / a, a / p)


def collect_base_scans(
    env: Any,
    records: list[dict[str, Any]],
    catalog_stats: dict[str, Any],
    column_stats: dict[str, Any],
    cap_mask: dict[str, Any],
    cache_path: Path,
    *,
    refresh: bool = False,
) -> dict[str, dict[str, dict[str, float]]]:
    out: dict[str, dict[str, dict[str, float]]] = {}
    if cache_path.exists() and not refresh:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("schema") == "ggqo.stage8.base-scans.v1":
            out = dict(cached["queries"])

    added = 0
    for r in records:
        q = r["query"]
        bench, qid = q["bench"], str(int(q["id"]))
        qk = f"{bench}:{qid}"
        if qk in out and not refresh:
            continue
        g = build_query_graph_from_sql(
            q["sql"], bench=bench, query_id=qid,
            catalog_stats=catalog_stats, column_stats=column_stats, capability_mask=cap_mask,
        )
        scans: dict[str, dict[str, float]] = {}
        for alias in g.relations:
            tbl = g.table_names[alias]
            lpreds = g.local_predicates.get(alias, [])
            where_clause = f" WHERE {' AND '.join(lpreds)}" if lpreds else ""
            sql1 = f"SELECT 1 FROM {tbl} AS {alias}{where_clause}"
            plan, res = explain_json(
                env, bench, sql1,
                ["SET max_parallel_workers_per_gather = 0", "SET pg_strom.enabled = off"],
                analyze=False,
            )
            assert res.rc == 0, f"Single-table EXPLAIN failed on {qk}.{alias}: {res.err}"
            p = plan["Plan"] if "Plan" in plan else plan
            scans[alias] = {
                "plan_rows": float(p.get("Plan Rows", g.base_rows[alias])),
                "width": float(p.get("Plan Width", g.widths[alias])),
            }
        out[qk] = scans
        added += 1

    if added > 0 or not cache_path.exists() or refresh:
        cache_path.write_text(
            json.dumps({"schema": "ggqo.stage8.base-scans.v1", "queries": out}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return out


def extract_join_labels_from_explain(plan: dict[str, Any]) -> dict[tuple[str, ...], dict[str, float]]:
    """按并行感知口径提取每个连接子集（按表别名集合键控）的真实总行数与 PG 原生估计总行数。"""
    labels: dict[tuple[str, ...], dict[str, float]] = {}
    root = plan["Plan"] if "Plan" in plan else plan

    def _alias_set(node: dict[str, Any]) -> tuple[str, ...]:
        aliases: set[str] = set()

        def _walk(cur: dict[str, Any]) -> None:
            if "Alias" in cur and isinstance(cur["Alias"], str):
                aliases.add(cur["Alias"].lower())
            for ch in cur.get("Plans") or []:
                _walk(ch)

        _walk(node)
        return tuple(sorted(aliases))

    def visit(node: dict[str, Any], par_workers: int = 0, inside_nl_inner: bool = False) -> None:
        nt = node.get("Node Type", "")
        next_w = int(node.get("Workers Planned") or 0) if nt in ("Gather", "Gather Merge") else par_workers
        loops = float(node.get("Actual Loops") or 0.0)
        arows = node.get("Actual Rows")
        prows = node.get("Plan Rows")
        par_aware = bool(node.get("Parallel Aware", False))
        children = node.get("Plans") or []

        if not inside_nl_inner and loops > 0 and arows is not None and prows is not None:
            if nt in ("Hash Join", "Merge Join", "Nested Loop") and len(children) == 2:
                if par_aware and par_workers > 0:
                    tot_act = float(arows) * loops
                    tot_plan = float(prows) * pg_parallel_divisor(par_workers)
                else:
                    tot_act = float(arows)
                    tot_plan = float(prows)
                key = _alias_set(node)
                if len(key) >= 2:
                    labels[key] = {
                        "actual_rows": max(0.0, tot_act),
                        "plan_rows": max(0.0, tot_plan),
                    }

        for idx, ch in enumerate(children):
            ch_nl_in = inside_nl_inner or (nt == "Nested Loop" and idx == 1)
            visit(ch, next_w, ch_nl_in)

    visit(root)
    return labels


def build_tree_dataset(
    records: list[dict[str, Any]],
    base_scans: dict[str, dict[str, dict[str, float]]],
    catalog_stats: dict[str, Any],
    column_stats: dict[str, Any],
    cap_mask: dict[str, Any],
) -> list[dict[str, Any]]:
    dataset: list[dict[str, Any]] = []
    for r in records:
        q = r["query"]
        bench, qid, split = q["bench"], str(int(q["id"])), q["split"]
        if split == "test":
            raise RuntimeError("禁止接触正式测试集 test！")
        qk = f"{bench}:{qid}"
        sc = base_scans[qk]
        scan_rows = {a: v["plan_rows"] for a, v in sc.items()}
        scan_widths = {a: v["width"] for a, v in sc.items()}
        g = build_query_graph_from_sql(
            q["sql"], bench=bench, query_id=qid,
            catalog_stats=catalog_stats, column_stats=column_stats,
            scan_rows=scan_rows, scan_widths=scan_widths,
            capability_mask=cap_mask,
        )
        if g.n < 2:
            continue
        try:
            dp = encode_explain_plan(g, r["actual"]["plan"])
        except Exception:
            continue
        jlabels = extract_join_labels_from_explain(r["actual"]["plan"])
        matched = 0
        for node in dp.root.iter_postorder():
            if not node.is_leaf and tuple(sorted(node.aliases)) in jlabels:
                matched += 1
        if matched == 0:
            continue
        dataset.append({
            "qid": qk,
            "bench": bench,
            "split": split,
            "graph": g,
            "root": dp.root,
            "labels": jlabels,
        })
    return dataset


def _compile_batched_trees(items: list[dict[str, Any]]) -> dict[str, Any]:
    """把多棵连接树按树高分批编译为纯张量索引，使每轮递归前向仅需 O(max_depth) 次批量调用。"""
    leaf_log_rows: list[float] = []
    leaf_log_base: list[float] = []
    leaf_n_rels: list[float] = []
    leaf_n_lpred: list[float] = []
    leaf_width: list[float] = []
    bench_code: list[int] = []  # 0=tpch, 1=tpcds, 2=job

    node_id_counter = 0

    # 两遍：先收集叶节点与结构，再按深度统一编号
    raw_trees = []
    for it in items:
        g = it["graph"]
        b_idx = 0 if it["bench"] == "tpch" else (1 if it["bench"] == "tpcds" else 2)
        node_map: dict[int, int] = {}
        depths: dict[int, int] = {}

        def _visit_collect(cur: Any) -> int:
            nonlocal node_id_counter
            if cur.is_leaf:
                nid = node_id_counter
                node_id_counter += 1
                alias = cur.aliases[0]
                rows = max(0.0, float(g.rows.get(alias, g.base_rows.get(alias, 1000.0))))
                base = max(1.0, float(g.base_rows.get(alias, max(1.0, rows))))
                width = max(4.0, float(g.widths.get(alias, 64.0)))
                leaf_log_rows.append(math.log1p(rows))
                leaf_log_base.append(math.log1p(base))
                leaf_n_rels.append(1.0)
                leaf_n_lpred.append(float(len(g.local_predicates.get(alias, []))))
                leaf_width.append(width)
                bench_code.append(b_idx)
                node_map[id(cur)] = nid
                depths[id(cur)] = 0
                return 0
            d1 = _visit_collect(cur.outer)
            d2 = _visit_collect(cur.inner)
            d = 1 + max(d1, d2)
            depths[id(cur)] = d
            raw_trees.append((d, it, cur, node_map))
            return d

        _visit_collect(it["root"])

    n_leaves = node_id_counter
    levels_compiled: list[dict[str, torch.Tensor]] = []
    max_d = max((x[0] for x in raw_trees), default=0)
    for d in range(1, max_d + 1):
        batch = [x for x in raw_trees if x[0] == d]
        lids, rids, ews, lkds, lnns, pkfs, necs, b_tpch, b_tpcds, b_job, has_lab, targ = (
            [], [], [], [], [], [], [], [], [], [], [], [],
        )
        for _d, it, cur, nmap in batch:
            g = it["graph"]
            nid = node_id_counter
            node_id_counter += 1
            nmap[id(cur)] = nid
            lids.append(nmap[id(cur.outer)])
            rids.append(nmap[id(cur.inner)])
            l_idx = [g.alias_index(a) for a in cur.outer.aliases]
            r_idx = [g.alias_index(a) for a in cur.inner.aliases]
            cut = g.cut_join_domain_stats(l_idx, r_idx)
            ews.append(float(cut["ew_sum"].item()))
            lkds.append(float(cut["log_key_dom"].item()))
            lnns.append(float(cut["log_non_null"].item()))
            pkfs.append(float(cut["pk_fk_frac"].item()))
            necs.append(float(cut["n_distinct_ecs"].item()))
            b_tpch.append(1.0 if it["bench"] == "tpch" else 0.0)
            b_tpcds.append(1.0 if it["bench"] == "tpcds" else 0.0)
            b_job.append(1.0 if it["bench"] == "job" else 0.0)
            key = tuple(sorted(cur.aliases))
            lab = it["labels"].get(key)
            has_lab.append(lab is not None)
            targ.append(math.log1p(lab["actual_rows"]) if lab is not None else 0.0)
        levels_compiled.append({
            "lids": torch.tensor(lids, dtype=torch.long),
            "rids": torch.tensor(rids, dtype=torch.long),
            "ew": torch.tensor(ews, dtype=torch.float32),
            "log_key_dom": torch.tensor(lkds, dtype=torch.float32),
            "log_non_null": torch.tensor(lnns, dtype=torch.float32),
            "pk_fk_frac": torch.tensor(pkfs, dtype=torch.float32),
            "n_distinct_ecs": torch.tensor(necs, dtype=torch.float32),
            "is_tpch": torch.tensor(b_tpch, dtype=torch.float32),
            "is_tpcds": torch.tensor(b_tpcds, dtype=torch.float32),
            "is_job": torch.tensor(b_job, dtype=torch.float32),
            "has_lab": torch.tensor(has_lab, dtype=torch.bool),
            "target_log": torch.tensor(targ, dtype=torch.float32),
        })

    return {
        "n_leaves": n_leaves,
        "leaf_log_rows": torch.tensor(leaf_log_rows, dtype=torch.float32),
        "leaf_log_base": torch.tensor(leaf_log_base, dtype=torch.float32),
        "leaf_n_rels": torch.tensor(leaf_n_rels, dtype=torch.float32),
        "leaf_n_lpred": torch.tensor(leaf_n_lpred, dtype=torch.float32),
        "leaf_width": torch.tensor(leaf_width, dtype=torch.float32),
        "levels": levels_compiled,
    }


def _forward_batched_trees(
    model: DiffCardinalityEstimator,
    compiled: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """按深度批量递归展开所有树，数学上与逐节点 predict_join_node 完全一致。"""
    def _smax(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
        return 0.5 * (a + b + torch.sqrt((a - b) ** 2 + eps * eps))

    def _smin(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
        return 0.5 * (a + b - torch.sqrt((a - b) ** 2 + eps * eps))

    log_rows = compiled["leaf_log_rows"]
    log_base = compiled["leaf_log_base"]
    n_rels = compiled["leaf_n_rels"]
    n_lpred = compiled["leaf_n_lpred"]
    width = compiled["leaf_width"]

    all_preds: list[torch.Tensor] = []
    all_targs: list[torch.Tensor] = []
    all_feats: list[torch.Tensor] = []

    for lv in compiled["levels"]:
        lids, rids = lv["lids"], lv["rids"]
        ll, lr = log_rows[lids], log_rows[rids]
        bl, br = log_base[lids], log_base[rids]
        nl, nr = n_rels[lids], n_rels[rids]
        pl, pr = n_lpred[lids], n_lpred[rids]
        wl, wr = width[lids], width[rids]
        ew = lv["ew"]

        log_min_c = _smin(ll, lr)
        log_max_c = _smax(ll, lr)
        log_min_b = _smin(bl, br)
        log_max_b = _smax(bl, br)
        log_sel_l = (ll - bl).clamp(-20.0, 5.0)
        log_sel_r = (lr - br).clamp(-20.0, 5.0)
        log_sel_min = _smin(log_sel_l, log_sel_r)
        log_sel_max = _smax(log_sel_l, log_sel_r)
        key_dom = lv["log_key_dom"]
        nn_log = lv["log_non_null"]
        pk_f = lv["pk_fk_frac"]
        n_ecs = lv["n_distinct_ecs"]
        log_indep = F.softplus(ll + lr + nn_log - key_dom, beta=2.0).clamp(max=22.0)
        key_vs_base = (key_dom - log_max_b).clamp(-15.0, 15.0)
        log_corr_gap = (log_min_c - log_indep).clamp(-15.0, 15.0)
        tot_rels = (nl + nr).clamp(min=2.0)
        cycle_dens = ew / tot_rels

        feats = torch.stack([
            ll + lr,
            (log_max_c - log_min_c).clamp(min=0.0),
            log_min_c,
            log_max_c,
            log_min_b,
            log_max_b,
            log_sel_min,
            log_sel_max,
            log_indep,
            log_corr_gap,
            key_dom,
            key_vs_base,
            pk_f,
            torch.log1p(n_ecs.clamp(min=0.0)),
            torch.log1p(_smin(nl, nr).clamp(min=0.0)),
            torch.log1p(_smax(nl, nr).clamp(min=0.0)),
            torch.log1p(tot_rels),
            torch.log1p(ew.clamp(min=0.0)),
            cycle_dens,
            torch.log1p((pl + pr).clamp(min=0.0)),
            torch.log1p(_smin(wl, wr).clamp(min=0.0)),
            torch.log1p(_smax(wl, wr).clamp(min=0.0)),
            lv["is_tpch"],
            lv["is_tpcds"],
            lv["is_job"],
        ], dim=-1)
        log_out, _ = model.forward_step(feats, log_indep)

        mask = lv["has_lab"]
        if mask.any():
            all_preds.append(log_out[mask])
            all_targs.append(lv["target_log"][mask])
            all_feats.append(feats[mask])

        log_rows = torch.cat([log_rows, log_out], dim=0)
        log_base = torch.cat([log_base, log_max_b], dim=0)
        n_rels = torch.cat([n_rels, tot_rels], dim=0)
        n_lpred = torch.cat([n_lpred, pl + pr], dim=0)
        width = torch.cat([width, (wl + wr).clamp(max=2048.0)], dim=0)

    return torch.cat(all_preds, dim=0), torch.cat(all_targs, dim=0), all_feats


def compute_norm_stats(
    items: list[dict[str, Any]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """用零修正锚点批量展开 dev 树，统计 21 维特征均值与标准差（仅用 dev）。"""
    probe = DiffCardinalityEstimator(hidden_dim=16)
    probe.eval()
    compiled = _compile_batched_trees(items)
    with torch.no_grad():
        _, _, feat_blocks = _forward_batched_trees(probe, compiled)
    mat = torch.cat(feat_blocks, dim=0)
    mean = mat.mean(dim=0)
    std = mat.std(dim=0).clamp(min=1e-2)
    return mean, std


def evaluate_dataset(
    model: DiffCardinalityEstimator,
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    model.eval()
    model_qes: list[float] = []
    pg_qes: list[float] = []
    anchor_qes: list[float] = []
    model_log_errs: list[float] = []
    pg_log_errs: list[float] = []
    by_bench: dict[str, dict[str, list[float]]] = {}
    per_node: list[dict[str, Any]] = []

    with torch.no_grad():
        for it in items:
            memo = model.predict_join_node(it["graph"], it["root"])
            for k, lab in it["labels"].items():
                if k not in memo or "log_anchor" not in memo[k]:
                    continue
                st = memo[k]
                actual = lab["actual_rows"]
                pg_pr = lab["plan_rows"]
                pred = float(st["rows"].item())
                anch = float(torch.expm1(st["log_anchor"]).clamp(min=0.0).item())
                qe_m = q_error(pred, actual)
                qe_p = q_error(pg_pr, actual)
                qe_a = q_error(anch, actual)
                model_qes.append(qe_m)
                pg_qes.append(qe_p)
                anchor_qes.append(qe_a)
                model_log_errs.append(abs(math.log1p(pred) - math.log1p(actual)))
                pg_log_errs.append(abs(math.log1p(pg_pr) - math.log1p(actual)))
                b = it["bench"]
                by_bench.setdefault(b, {"model": [], "pg": [], "anchor": []})
                by_bench[b]["model"].append(qe_m)
                by_bench[b]["pg"].append(qe_p)
                by_bench[b]["anchor"].append(qe_a)
                per_node.append({
                    "qid": it["qid"], "bench": b, "relset": list(k),
                    "actual": actual, "pg_plan": pg_pr, "pred": pred,
                    "qerr_model": qe_m, "qerr_pg": qe_p,
                })

    def _stats(vals: list[float]) -> dict[str, float]:
        s = sorted(vals)
        if not s:
            return {"n": 0}
        return {
            "n": len(s),
            "median": float(statistics.median(s)),
            "p90": float(s[int(0.9 * (len(s) - 1))]),
            "p95": float(s[int(0.95 * (len(s) - 1))]),
            "max": float(s[-1]),
            "geomean": float(math.exp(sum(math.log(max(v, 1.0)) for v in s) / len(s))),
        }

    return {
        "model": {**_stats(model_qes), "log_mae": float(statistics.mean(model_log_errs))},
        "pg_native": {**_stats(pg_qes), "log_mae": float(statistics.mean(pg_log_errs))},
        "anchor_only": _stats(anchor_qes),
        "by_bench": {
            b: {m: _stats(v) for m, v in d.items()}
            for b, d in sorted(by_bench.items())
        },
        "worst_5_model": sorted(per_node, key=lambda x: -x["qerr_model"])[:5],
    }


def train_model(
    train_items: list[dict[str, Any]],
    *,
    hidden_dim: int,
    lr: float,
    weight_decay: float,
    epochs: int,
    seed: int = 42,
) -> DiffCardinalityEstimator:
    torch.manual_seed(seed)
    np.random.seed(seed)
    compiled = _compile_batched_trees(train_items)
    model = DiffCardinalityEstimator(hidden_dim=hidden_dim, dropout=0.05)
    mean, std = compute_norm_stats(train_items)
    model.set_feature_norm(mean, std)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    for _ep in range(epochs):
        model.train()
        opt.zero_grad()
        preds, targs, _ = _forward_batched_trees(model, compiled)
        loss = F.smooth_l1_loss(preds, targs, beta=0.5)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    model.eval()
    return model


def run_dev_cv(dev_items: list[dict[str, Any]], k_folds: int = 5) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    # 确定性按查询 ID 排序分折（按查询整棵树隔离，绝不跨折泄露同查询节点）
    ordered = sorted(dev_items, key=lambda x: x["qid"])
    folds: list[list[dict[str, Any]]] = [[] for _ in range(k_folds)]
    for i, it in enumerate(ordered):
        folds[i % k_folds].append(it)

    grid = [
        {"hidden_dim": 32, "lr": 1e-2, "weight_decay": 1e-2, "epochs": 180},
        {"hidden_dim": 48, "lr": 1e-2, "weight_decay": 2e-2, "epochs": 220},
        {"hidden_dim": 48, "lr": 5e-3, "weight_decay": 5e-2, "epochs": 260},
        {"hidden_dim": 64, "lr": 8e-3, "weight_decay": 5e-2, "epochs": 240},
    ]

    cv_rows: list[dict[str, Any]] = []
    for cfg in grid:
        fold_log_maes: list[float] = []
        fold_meds: list[float] = []
        fold_p90s: list[float] = []
        for fi in range(k_folds):
            val_f = folds[fi]
            tr_f = [x for j in range(k_folds) if j != fi for x in folds[j]]
            m = train_model(tr_f, **cfg, seed=42 + fi)
            ev = evaluate_dataset(m, val_f)
            fold_log_maes.append(ev["model"]["log_mae"])
            fold_meds.append(ev["model"]["median"])
            fold_p90s.append(ev["model"]["p90"])
        cv_rows.append({
            "cfg": cfg,
            "cv_mean_log_mae": float(statistics.mean(fold_log_maes)),
            "cv_mean_median_qerr": float(statistics.mean(fold_meds)),
            "cv_mean_p90_qerr": float(statistics.mean(fold_p90s)),
        })

    best = min(cv_rows, key=lambda r: r["cv_mean_log_mae"])
    return best["cfg"], cv_rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output directory under results_local/stage8/")
    ap.add_argument("--refresh-base-scans", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = load_env(ROOT / "configs" / "local.yaml")
    catalog_stats = load_catalog_stats(CATALOG_PATH)
    column_stats = load_column_stats(COL_STATS_PATH)
    cap_mask = json.loads(CAP_MASK_PATH.read_text(encoding="utf-8"))
    records = [json.loads(l) for l in CPU_REF_PATH.open(encoding="utf-8") if l.strip()]
    cal_records = (
        [json.loads(l) for l in CAL_TREES_PATH.open(encoding="utf-8") if l.strip()]
        if CAL_TREES_PATH.exists()
        else []
    )
    all_records = records + cal_records

    base_scans = collect_base_scans(
        env, all_records, catalog_stats, column_stats, cap_mask, BASE_SCANS_PATH,
        refresh=args.refresh_base_scans,
    )
    dataset = build_tree_dataset(all_records, base_scans, catalog_stats, column_stats, cap_mask)
    dev_items = [x for x in dataset if x["split"] == "dev"]
    cal_items = [x for x in dataset if x["split"] == "cal"]
    train_items = dev_items + cal_items
    val_items = [x for x in dataset if x["split"] == "val"]
    print(f"Dataset built: train(dev+cal)={len(train_items)} (dev={len(dev_items)}, cal={len(cal_items)}), val={len(val_items)} queries (0 test queries)", flush=True)

    best_cfg, cv_rows = run_dev_cv(train_items, k_folds=5)
    print("5-fold (dev+cal) CV results:", flush=True)
    for row in cv_rows:
        print(f"  cfg={row['cfg']} -> log_mae={row['cv_mean_log_mae']:.4f}, "
              f"med_qerr={row['cv_mean_median_qerr']:.2f}, p90_qerr={row['cv_mean_p90_qerr']:.2f}", flush=True)
    print("Selected best_cfg (train CV only):", best_cfg, flush=True)

    final_model = train_model(train_items, **best_cfg, seed=42)
    dev_eval = evaluate_dataset(final_model, dev_items)
    train_eval = evaluate_dataset(final_model, train_items)
    val_eval = evaluate_dataset(final_model, val_items)

    n_params = sum(p.numel() for p in final_model.parameters())
    meta = {
        "best_cfg": best_cfg,
        "n_params": n_params,
        "train_queries": len(train_items),
        "dev_queries": len(dev_items),
        "cal_queries": len(cal_items),
        "val_queries": len(val_items),
        "train_eval": {k: v for k, v in train_eval.items() if k != "worst_5_model"},
        "dev_eval": {k: v for k, v in dev_eval.items() if k != "worst_5_model"},
        "val_eval": {k: v for k, v in val_eval.items() if k != "worst_5_model"},
    }
    final_model.save_checkpoint(CKPT_PATH, metadata=meta)

    summary = {
        "schema": "ggqo.stage8.cardinality-eval.v2",
        "checkpoint": str(CKPT_PATH.relative_to(ROOT)),
        "base_scans_cache": str(BASE_SCANS_PATH.relative_to(ROOT)),
        "column_stats": str(COL_STATS_PATH.relative_to(ROOT)),
        "n_params": n_params,
        "train_cv": cv_rows,
        "selected_cfg": best_cfg,
        "train_dev_cal": train_eval,
        "dev": dev_eval,
        "val": val_eval,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Final Evaluation (strict bottom-up recursive prediction from single-table Plan Rows) ===")
    for name, ev_d in [("DEV", dev_eval), ("VAL (Independent Holdout)", val_eval)]:
        m, pg, an = ev_d["model"], ev_d["pg_native"], ev_d["anchor_only"]
        print(f"  [{name}] (n={m['n']} join nodes)")
        print(f"    PG Native  : med={pg['median']:.2f}, p90={pg['p90']:.2f}, max={pg['max']:.1f}, log_mae={pg['log_mae']:.3f}")
        print(f"    Anchor Only: med={an['median']:.2f}, p90={an['p90']:.2f}, max={an['max']:.1f}")
        print(f"    Stage8 MLP : med={m['median']:.2f}, p90={m['p90']:.2f}, max={m['max']:.1f}, log_mae={m['log_mae']:.3f}")
        for b, bd in ev_d["by_bench"].items():
            print(f"      {b:5s} (n={bd['model']['n']:3d}): PG med={bd['pg']['median']:.2f} -> Stage8 med={bd['model']['median']:.2f}, p90={bd['model']['p90']:.2f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
