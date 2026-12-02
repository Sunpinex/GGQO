#!/usr/bin/env python3
"""阶段 7 步骤 7.1 验收脚本：核对 pg_strom.cost_adapter = off / native / model 的
四段投影一致性、子路径复用一致性、C-vs-Python 公式对账、5 类异常回退与单查询实测执行。"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.costmodel import GreyBoxHeteroCostModel, TUPLE_HEADER_BYTES  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402
from ggqo.plan import plan_hash  # noqa: E402

HW_CONFIG_PATH = ROOT / "configs" / "hardware_config.json"
STAGE5_NATIVE_SUMMARY = (
    ROOT
    / "results_local"
    / "acceptance"
    / "stage5-native-cost-20261130-143721.w0ylrpxn"
    / "summary.json"
)
CPU_REF_PATH = ROOT / "results" / "stage5" / "frozen" / "cpu-reference.jsonl"

GOLDEN_CASES = [
    {
        "name": "q6-scan",
        "bench": "tpch",
        "qid": "6",
        "db": "tpch",
        "sql_path": ROOT / "data" / "tpch_queries" / "tpch-06.sql",
        "prelude": [
            "SET jit = off",
            "SET pg_strom.enabled = on",
            "SET pg_strom.cpu_fallback = off",
            "SET pg_strom.gpu_setup_cost = 0",
            "SET pg_strom.gpu_tuple_cost = 0",
            "SET pg_strom.gpu_operator_cost = 0",
            "SET max_parallel_workers_per_gather = 0",
            "SET pg_strom.enable_gpupreagg = off",
        ],
    },
    {
        "name": "q6-native",
        "bench": "tpch",
        "qid": "6",
        "db": "tpch",
        "sql_path": ROOT / "data" / "tpch_queries" / "tpch-06.sql",
        "prelude": [
            "SET jit = off",
            "SET pg_strom.enabled = on",
            "SET pg_strom.cpu_fallback = off",
        ],
    },
    {
        "name": "q12-fused",
        "bench": "tpch",
        "qid": "12",
        "db": "tpch",
        "sql_path": ROOT / "data" / "tpch_queries" / "tpch-12.sql",
        "prelude": [
            "SET jit = off",
            "SET pg_strom.enabled = on",
            "SET pg_strom.cpu_fallback = off",
            "SET pg_strom.gpu_setup_cost = 0",
            "SET pg_strom.gpu_tuple_cost = 0",
            "SET pg_strom.gpu_operator_cost = 0",
            "SET max_parallel_workers_per_gather = 0",
        ],
    },
    {
        "name": "tpcds52",
        "bench": "tpcds",
        "qid": "52",
        "db": "tpcds",
        "sql_path": ROOT / "data" / "tpcds_queries" / "query52.sql",
        "prelude": [
            "SET jit = off",
            "SET pg_strom.enabled = on",
            "SET pg_strom.cpu_fallback = off",
            "SET pg_strom.gpu_setup_cost = 0",
            "SET pg_strom.gpu_tuple_cost = 0",
            "SET pg_strom.gpu_operator_cost = 0",
        ],
    },
    {
        "name": "job109",
        "bench": "job",
        "qid": "109",
        "db": "job",
        "sql_path": ROOT / "data" / "job_queries" / "job-109.sql",
        "prelude": [
            "SET jit = off",
            "SET pg_strom.enabled = on",
            "SET pg_strom.cpu_fallback = off",
            "SET pg_strom.gpu_setup_cost = 0",
            "SET pg_strom.gpu_tuple_cost = 0",
            "SET pg_strom.gpu_operator_cost = 0",
        ],
    },
]

CANDIDATE_RE = re.compile(
    r"GGQO cost candidate level=(\d+) input=([^\s]+) inner_rows=([^\s]+) "
    r"output=([^\s]+) divisor=([^\s]+) provider=([^\s]+) base=(\d+) "
    r"cpu_outer=(\d+) workers=(\d+) relids=(\[[^\]]*\]) required=(\[[^\]]*\]) "
    r"children=([^\s]*) s=([^\s]+) i=([^\s]+) r=([^\s]+) f=([^\s]+) "
    r"startup=([^\s]+) total=([^\s]+) adapter=([^\s]+)(?: reason=([^\s]+))?"
)
TRACKER_RE = re.compile(
    r"GGQO cost (remember|lookup) decision=([^\s]+) level=(\d+) "
    r"parallel=(\d+) relids=(\[[^\]]*\]) rev=(\d+) selected_new=(\d+)"
    r"(?: provider=([^\s]+).*?s=([^\s]+) i=([^\s]+) r=([^\s]+))?"
)


def parse_audit(stderr: str) -> dict[str, Any]:
    candidates = []
    trackers = []
    warnings = []
    for line in stderr.splitlines():
        if "WARNING:" in line and "GGQO cost_adapter fallback" in line:
            warnings.append(line.strip())
        m = CANDIDATE_RE.search(line)
        if m:
            candidates.append(
                {
                    "level": int(m.group(1)),
                    "input_rows": float(m.group(2)),
                    "inner_rows": float(m.group(3)),
                    "output_rows": float(m.group(4)),
                    "divisor": float(m.group(5)),
                    "provider": m.group(6),
                    "base": int(m.group(7)),
                    "cpu_outer": int(m.group(8)),
                    "workers": int(m.group(9)),
                    "relids": m.group(10),
                    "required": m.group(11),
                    "children": m.group(12),
                    "s": float(m.group(13)),
                    "i": float(m.group(14)),
                    "r": float(m.group(15)),
                    "f": float(m.group(16)),
                    "startup": float(m.group(17)),
                    "total": float(m.group(18)),
                    "adapter": m.group(19),
                    "reason": m.group(20),
                }
            )
            continue
        tm = TRACKER_RE.search(line)
        if tm:
            trackers.append(
                {
                    "kind": tm.group(1),
                    "decision": tm.group(2),
                    "level": int(tm.group(3)),
                    "parallel": int(tm.group(4)),
                    "relids": tm.group(5),
                    "rev": int(tm.group(6)),
                    "selected_new": int(tm.group(7)),
                    "provider": tm.group(8),
                    "s": float(tm.group(9)) if tm.group(9) is not None else None,
                    "i": float(tm.group(10)) if tm.group(10) is not None else None,
                    "r": float(tm.group(11)) if tm.group(11) is not None else None,
                }
            )
    return {"candidates": candidates, "trackers": trackers, "warnings": warnings}


def check_projection_and_tracker(audit: dict[str, Any]) -> dict[str, Any]:
    proj_errors = []
    for idx, c in enumerate(audit["candidates"]):
        prov = c["provider"]
        s, i, r, f = c["s"], c["i"], c["r"], c["f"]
        if prov == "GpuJoin":
            exp_startup = s + i
            exp_total = s + i + r + f
        else:
            # GpuScan / GpuPreAgg
            exp_startup = s
            exp_total = s + r + f
        tol = 1e-6 * max(1.0, abs(exp_total), abs(c["total"]))
        if abs(c["startup"] - exp_startup) > tol or abs(c["total"] - exp_total) > tol:
            proj_errors.append(
                {
                    "idx": idx,
                    "provider": prov,
                    "s": s,
                    "i": i,
                    "r": r,
                    "f": f,
                    "startup": c["startup"],
                    "exp_startup": exp_startup,
                    "total": c["total"],
                    "exp_total": exp_total,
                }
            )
        if not all(math.isfinite(x) and x >= 0.0 for x in (s, i, r, f, c["startup"], c["total"])):
            proj_errors.append({"idx": idx, "provider": prov, "error": "nonfinite_or_negative"})

    # Check tracker revision monotonic consistency: every lookup hit must match latest remember rev
    latest_rev: dict[tuple[int, int, str], int] = {}
    latest_sir: dict[tuple[int, int, str], float] = {}
    tracker_errors = []
    for t in audit["trackers"]:
        key = (t["level"], t["parallel"], t["relids"])
        if t["kind"] == "remember":
            sir = None
            if t["s"] is not None and t["i"] is not None and t["r"] is not None:
                sir = t["s"] + t["i"] + t["r"]
            if key in latest_sir and sir is not None:
                # Winner must never increase s+i+r
                if sir > latest_sir[key] + 1e-6 * max(1.0, abs(latest_sir[key])):
                    tracker_errors.append({"event": t, "prev_sir": latest_sir[key], "sir": sir})
            latest_rev[key] = t["rev"]
            if sir is not None:
                latest_sir[key] = sir
        elif t["kind"] == "lookup" and t["decision"] == "hit":
            if key in latest_rev and t["rev"] != latest_rev[key]:
                tracker_errors.append({"event": t, "expected_rev": latest_rev[key]})

    status_counts: dict[str, int] = {}
    for c in audit["candidates"]:
        status_counts[c["adapter"]] = status_counts.get(c["adapter"], 0) + 1

    return {
        "candidate_count": len(audit["candidates"]),
        "status_counts": status_counts,
        "all_projections_equal": len(proj_errors) == 0,
        "projection_errors": proj_errors[:5],
        "lookup_revisions_match_registered_winner": len(tracker_errors) == 0,
        "tracker_errors": tracker_errors[:5],
        "warning_count": len(audit["warnings"]),
    }


def explain_with_audit(env, db: str, prelude: list[str], sql: str) -> tuple[dict[str, Any], str]:
    stmts = list(prelude) + [f"EXPLAIN (FORMAT JSON, VERBOSE) {sql}"]
    res = run_psql(env, db, stmts, timeout_s=60)
    if res.rc != 0:
        raise RuntimeError(f"EXPLAIN failed on {db}: {res.err}")
    doc = json.loads(res.out)[0]
    return doc, res.err


def verify_c_python_parity(env, model: GreyBoxHeteroCostModel) -> dict[str, Any]:
    """Compare C cost_adapter=model 4-segment output vs Python GreyBoxHeteroCostModel.gpu_cost_segments
    on TPC-H Q6 (GpuScan and GpuPreAgg) under w=0 and w=2."""
    # Query exact relpages & reltuples of lineitem from live PG catalog
    cat_res = run_psql(
        env,
        "tpch",
        ["SELECT relpages, reltuples FROM pg_class WHERE relname = 'lineitem'"],
        timeout_s=30,
    )
    relpages_str, reltuples_str = cat_res.out.strip().split("|")
    relpages = float(relpages_str)
    reltuples = float(reltuples_str)

    sql = (ROOT / "data" / "tpch_queries" / "tpch-06.sql").read_text(encoding="utf-8").strip().rstrip(";")
    checks = []
    for workers in (0, 2):
        prelude = [
            "SET jit = off",
            "SET pg_strom.enabled = on",
            "SET pg_strom.cpu_fallback = off",
            "SET pg_strom.cost_adapter = model",
            f"SET pg_strom.cost_model_config = '{HW_CONFIG_PATH}'",
            "SET pg_strom.cost_adapter_audit = on",
            f"SET max_parallel_workers_per_gather = {workers}",
        ]
        doc, err = explain_with_audit(env, "tpch", prelude, sql)
        audit = parse_audit(err)

        # Find GpuScan and GpuPreAgg candidates matching workers
        scan_cands = [c for c in audit["candidates"] if c["provider"] == "GpuScan" and c["workers"] == workers]
        preagg_cands = [c for c in audit["candidates"] if c["provider"] == "GpuPreAgg" and c["workers"] == workers]
        assert scan_cands, f"missing GpuScan candidate for workers={workers}"
        assert preagg_cands, f"missing GpuPreAgg candidate for workers={workers}"
        sc = scan_cands[0]
        pa = preagg_cands[0]

        # Extract output width from EXPLAIN Plan (for GpuScan we check reltarget width=16 for Q6,
        # and verify input bytes = max(relpages*8192, r_in*(w_out+24)))
        # Query actual width from EXPLAIN of GpuScan-only
        scan_only_doc, _ = explain_with_audit(
            env,
            "tpch",
            prelude + ["SET pg_strom.enable_gpupreagg = off", "SET pg_strom.cost_adapter_audit = off"],
            sql,
        )
        # Walk plan to find Custom Scan (GpuScan) or Seq Scan width on lineitem
        def find_width(node: dict[str, Any], target_provider: str | None = None) -> float:
            if target_provider and node.get("Custom Plan Provider") == target_provider:
                return float(node.get("Plan Width", 0.0))
            if target_provider is None and node.get("Relation Name") == "lineitem":
                return float(node.get("Plan Width", 0.0))
            for ch in node.get("Plans", []) or []:
                w = find_width(ch, target_provider)
                if w >= 0:
                    return w
            return -1.0

        scan_w = find_width(scan_only_doc["Plan"], None)
        preagg_w = find_width(doc["Plan"], "GpuPreAgg")
        assert scan_w >= 0 and preagg_w >= 0

        # Compute Python GPU Scan 4 segments using exact heap bytes = relpages * 8192
        b_pages = relpages * 8192.0
        b_est = sc["input_rows"] * (scan_w + TUPLE_HEADER_BYTES)
        b_in = max(b_pages, b_est)
        eff_in_width = b_in / max(sc["input_rows"], 1.0) - TUPLE_HEADER_BYTES

        # In PG planner, Gather already charges parallel_setup_cost; C GpuScan startup omits duplicate worker setup
        py_scan = model.gpu_cost_segments(
            "scan",
            input_rows=sc["input_rows"],
            input_width=eff_in_width,
            output_rows=sc["output_rows"],
            output_width=scan_w,
            workers=workers,
            cache_hit=0.0,
            to_cpu=1.0,
        )
        ms_per_cost = model.hw["pg_unit"]["ms_per_cost"]
        py_s = float(model.hw["scan"]["gpu_scan_startup_ms"]) / ms_per_cost
        py_i = float(py_scan["inner_ms"].item()) / ms_per_cost
        py_r = float(py_scan["run_ms"].item()) / ms_per_cost
        py_f = float(py_scan["final_ms"].item()) / ms_per_cost
        py_pub_s = py_s
        py_tot = py_s + py_r + py_f

        scan_diffs = {
            "s": abs(sc["s"] - py_s) / max(1.0, abs(py_s)),
            "i": abs(sc["i"] - py_i),
            "r": abs(sc["r"] - py_r) / max(1.0, abs(py_r)),
            "f": abs(sc["f"] - py_f) / max(1.0, abs(py_f)),
            "startup": abs(sc["startup"] - py_pub_s) / max(1.0, abs(py_pub_s)),
            "total": abs(sc["total"] - py_tot) / max(1.0, abs(py_tot)),
        }

        # Python GpuPreAgg on top of GpuScan
        py_pa = model.gpu_cost_segments(
            "preagg",
            input_rows=sc["output_rows"],
            output_rows=pa["output_rows"],
            output_width=preagg_w,
            workers=workers,
            to_cpu=1.0,
            fused_with_child=1.0,
        )
        py_pa_s = py_s + py_i + py_r + float(py_pa["run_ms"].item()) / ms_per_cost
        py_pa_f = float(py_pa["final_ms"].item()) / ms_per_cost
        py_pa_tot = py_pa_s + py_pa_f
        preagg_diffs = {
            "s": abs(pa["s"] - py_pa_s) / max(1.0, abs(py_pa_s)),
            "i": abs(pa["i"] - py_i),
            "r": abs(pa["r"] - 0.0),
            "f": abs(pa["f"] - py_pa_f) / max(1e-6, abs(py_pa_f)),
            "startup": abs(pa["startup"] - py_pa_s) / max(1.0, abs(py_pa_s)),
            "total": abs(pa["total"] - py_pa_tot) / max(1.0, abs(py_pa_tot)),
        }

        checks.append(
            {
                "workers": workers,
                "scan_rel_diffs": scan_diffs,
                "scan_max_diff": max(scan_diffs.values()),
                "preagg_rel_diffs": preagg_diffs,
                "preagg_max_diff": max(preagg_diffs.values()),
                "c_scan": {k: sc[k] for k in ("s", "i", "r", "f", "startup", "total")},
                "py_scan": {"s": py_s, "i": py_i, "r": py_r, "f": py_f, "startup": py_pub_s, "total": py_tot},
                "c_preagg": {k: pa[k] for k in ("s", "i", "r", "f", "startup", "total")},
                "py_preagg": {"s": py_pa_s, "i": py_i, "r": 0.0, "f": py_pa_f, "startup": py_pa_s, "total": py_pa_tot},
            }
        )

    passed = all(c["scan_max_diff"] < 1e-5 and c["preagg_max_diff"] < 1e-5 for c in checks)
    return {"passed": passed, "checks": checks}


def verify_fallbacks(env) -> dict[str, Any]:
    """Test 5 deterministic fallback failure modes on TPC-H Q12."""
    sql = (ROOT / "data" / "tpch_queries" / "tpch-12.sql").read_text(encoding="utf-8").strip().rstrip(";")
    base_prelude = [
        "SET jit = off",
        "SET pg_strom.enabled = on",
        "SET pg_strom.cpu_fallback = off",
        "SET max_parallel_workers_per_gather = 0",
    ]
    off_doc, _ = explain_with_audit(env, "tpch", base_prelude + ["SET pg_strom.cost_adapter = off"], sql)
    off_sha = plan_hash(off_doc["Plan"])
    off_cost = off_doc["Plan"]["Total Cost"]

    hw_data = json.loads(HW_CONFIG_PATH.read_text(encoding="utf-8"))
    results = []
    with tempfile.TemporaryDirectory(prefix="ggqo_s7_fb_") as td:
        tdp = Path(td)
        bad_json = tdp / "malformed.json"
        bad_json.write_text("{not valid json", encoding="utf-8")

        missing_field = json.loads(json.dumps(hw_data))
        del missing_field["pg_unit"]["ms_per_cost"]
        missing_path = tdp / "missing_field.json"
        missing_path.write_text(json.dumps(missing_field), encoding="utf-8")

        zero_rate = json.loads(json.dumps(hw_data))
        zero_rate["pg_unit"]["ms_per_cost"] = 0.0
        zero_path = tdp / "zero_rate.json"
        zero_path.write_text(json.dumps(zero_rate), encoding="utf-8")

        modes = [
            ("empty_path", "", "config_empty"),
            ("missing_file", str(tdp / "does_not_exist.json"), "config_stat_failed"),
            ("malformed_json", str(bad_json), "config_parse_error"),
            ("missing_field", str(missing_path), "config_missing_field"),
            ("zero_ms_per_cost", str(zero_path), "config_nonpositive_rate"),
        ]
        for label, cfg_path, exp_reason in modes:
            prelude = base_prelude + [
                "SET pg_strom.cost_adapter = model",
                f"SET pg_strom.cost_model_config = '{cfg_path}'",
                "SET pg_strom.cost_adapter_audit = on",
            ]
            doc, err = explain_with_audit(env, "tpch", prelude, sql)
            audit = parse_audit(err)
            reasons = sorted({c["reason"] for c in audit["candidates"] if c["reason"]})
            statuses = sorted({c["adapter"] for c in audit["candidates"]})
            plan_match = plan_hash(doc["Plan"]) == off_sha and doc["Plan"]["Total Cost"] == off_cost
            ok = (
                statuses == ["fallback"]
                and reasons == [exp_reason]
                and len(audit["warnings"]) >= 1
                and plan_match
            )
            results.append(
                {
                    "mode": label,
                    "expected_reason": exp_reason,
                    "observed_reasons": reasons,
                    "statuses": statuses,
                    "warning_count": len(audit["warnings"]),
                    "matches_off_plan_and_cost": plan_match,
                    "passed": ok,
                }
            )
    return {"passed": all(r["passed"] for r in results), "modes": results}


def verify_single_query_executions(env) -> dict[str, Any]:
    """Run live EXPLAIN (ANALYZE, FORMAT JSON) + result digest check on 4 queries with cost_adapter=model."""
    cpu_ref = {}
    with CPU_REF_PATH.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                cpu_ref[f"{r['query']['bench']}:{r['query']['id']}"] = r

    targets = [
        ("tpch", "6", ROOT / "data" / "tpch_queries" / "tpch-06.sql", 0),
        ("tpch", "12", ROOT / "data" / "tpch_queries" / "tpch-12.sql", 0),
        ("tpcds", "52", ROOT / "data" / "tpcds_queries" / "query52.sql", 2),
        ("job", "109", ROOT / "data" / "job_queries" / "job-109.sql", 2),
    ]
    rows = []
    for bench, qid, sql_path, w in targets:
        qkey = f"{bench}:{qid}"
        sql = sql_path.read_text(encoding="utf-8").strip().rstrip(";")
        prelude = [
            "SET statement_timeout = '30s'",
            "SET jit = off",
            "SET pg_strom.enabled = on",
            "SET pg_strom.cpu_fallback = off",
            "SET pg_strom.cost_adapter = model",
            f"SET pg_strom.cost_model_config = '{HW_CONFIG_PATH}'",
            f"SET max_parallel_workers_per_gather = {w}",
        ]
        # Execute EXPLAIN ANALYZE
        res = run_psql(env, bench, prelude + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=45)
        if res.rc != 0:
            rows.append({"query": qkey, "workers_guc": w, "passed": False, "error": res.err.strip()[:200]})
            continue
        doc = json.loads(res.out)[0]
        # Verify result digest
        n_rows, d_hash, dig_res = result_digest(env, bench, sql, prelude)
        ref_dig = cpu_ref[qkey]["result"]
        dig_ok = dig_res.rc == 0 and n_rows == ref_dig["n"] and d_hash == ref_dig["hash"]

        # Count GPU providers & workers
        gpu_nodes = 0
        providers = {}
        workers_planned = 0
        workers_launched = 0

        def walk(n: dict[str, Any]) -> None:
            nonlocal gpu_nodes, workers_planned, workers_launched
            prov = n.get("Custom Plan Provider")
            if prov and str(prov).startswith("Gpu"):
                gpu_nodes += 1
                providers[prov] = providers.get(prov, 0) + 1
            workers_planned = max(workers_planned, int(n.get("Workers Planned", 0) or 0))
            workers_launched = max(workers_launched, int(n.get("Workers Launched", 0) or 0))
            for ch in n.get("Plans", []) or []:
                walk(ch)

        walk(doc["Plan"])
        has_fallback_warn = "GGQO cost_adapter fallback" in res.err
        rows.append(
            {
                "query": qkey,
                "workers_guc": w,
                "execution_ms": round(float(doc["Execution Time"]), 3),
                "planning_ms": round(float(doc["Planning Time"]), 3),
                "total_cost": round(float(doc["Plan"]["Total Cost"]), 2),
                "gpu_nodes": gpu_nodes,
                "providers": providers,
                "workers_planned": workers_planned,
                "workers_launched": workers_launched,
                "digest_match": dig_ok,
                "fallback_warning": has_fallback_warn,
                "passed": dig_ok and not has_fallback_warn,
            }
        )
    return {"passed": all(r["passed"] for r in rows), "cases": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = load_env(ROOT / "configs" / "local.yaml")
    model = GreyBoxHeteroCostModel(hw_cfg=HW_CONFIG_PATH, use_residual=False)
    stage5_ref = json.loads(STAGE5_NATIVE_SUMMARY.read_text(encoding="utf-8"))

    # 1 & 2. Golden cases: off vs native regression + model 4-segment/tracker verification
    golden_results = {}
    all_golden_ok = True
    for case in GOLDEN_CASES:
        sql = case["sql_path"].read_text(encoding="utf-8").strip().rstrip(";")
        off_doc, off_err = explain_with_audit(
            env, case["db"], case["prelude"] + ["SET pg_strom.cost_adapter = off", "SET pg_strom.cost_adapter_audit = on"], sql,
        )
        nat_doc, nat_err = explain_with_audit(
            env, case["db"], case["prelude"] + ["SET pg_strom.cost_adapter = native", "SET pg_strom.cost_adapter_audit = on"], sql,
        )
        mod_doc, mod_err = explain_with_audit(
            env,
            case["db"],
            [
                "SET jit = off",
                "SET pg_strom.enabled = on",
                "SET pg_strom.cpu_fallback = off",
                "SET pg_strom.cost_adapter = model",
                f"SET pg_strom.cost_model_config = '{HW_CONFIG_PATH}'",
                "SET pg_strom.cost_adapter_audit = on",
            ]
            + [s for s in case["prelude"] if "max_parallel_workers_per_gather" in s or "enable_gpupreagg" in s],
            sql,
        )

        off_vs_nat = (
            plan_hash(off_doc["Plan"]) == plan_hash(nat_doc["Plan"])
            and off_doc["Plan"]["Startup Cost"] == nat_doc["Plan"]["Startup Cost"]
            and off_doc["Plan"]["Total Cost"] == nat_doc["Plan"]["Total Cost"]
        )
        ref_case = stage5_ref["cases"][case["name"]]
        matches_stage5_root = (
            off_doc["Plan"]["Startup Cost"] == ref_case["root_cost"]["Startup Cost"]
            and off_doc["Plan"]["Total Cost"] == ref_case["root_cost"]["Total Cost"]
        )

        nat_check = check_projection_and_tracker(parse_audit(nat_err))
        mod_check = check_projection_and_tracker(parse_audit(mod_err))
        mod_all_applied = (
            mod_check["candidate_count"] > 0
            and list(mod_check["status_counts"].keys()) == ["applied"]
            and mod_check["warning_count"] == 0
        )
        ok = (
            off_vs_nat
            and matches_stage5_root
            and nat_check["all_projections_equal"]
            and nat_check["lookup_revisions_match_registered_winner"]
            and mod_check["all_projections_equal"]
            and mod_check["lookup_revisions_match_registered_winner"]
            and mod_all_applied
        )
        if not ok:
            all_golden_ok = False
        golden_results[case["name"]] = {
            "off_equals_native": off_vs_nat,
            "matches_stage5_frozen_root_cost": matches_stage5_root,
            "native_audit": nat_check,
            "model_audit": mod_check,
            "model_root_cost": {
                "Startup Cost": mod_doc["Plan"]["Startup Cost"],
                "Total Cost": mod_doc["Plan"]["Total Cost"],
            },
            "passed": ok,
        }

    # 3. C-vs-Python formula parity
    parity = verify_c_python_parity(env, model)
    # 4. Deterministic fallback modes
    fallbacks = verify_fallbacks(env)
    # 5. Live single-query executions
    execs = verify_single_query_executions(env)

    summary = {
        "schema": "ggqo.stage7.adapter-verify.v1",
        "overall_passed": bool(all_golden_ok and parity["passed"] and fallbacks["passed"] and execs["passed"]),
        "golden_cases_passed": all_golden_ok,
        "golden_cases": golden_results,
        "c_python_parity": parity,
        "fallback_verification": fallbacks,
        "single_query_executions": execs,
    }
    out_file = out_dir / "summary.json"
    out_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "overall_passed": summary["overall_passed"],
        "golden_cases_passed": summary["golden_cases_passed"],
        "parity_passed": parity["passed"],
        "fallbacks_passed": fallbacks["passed"],
        "executions_passed": execs["passed"],
        "out": str(out_file),
    }, ensure_ascii=False, indent=2))
    for k, v in golden_results.items():
        print(f"  golden {k:10s}: passed={v['passed']} off==nat={v['off_equals_native']} s5_match={v['matches_stage5_frozen_root_cost']} mod_cands={v['model_audit']['candidate_count']} status={v['model_audit']['status_counts']} proj_ok={v['model_audit']['all_projections_equal']} trk_ok={v['model_audit']['lookup_revisions_match_registered_winner']}")
    for c in parity["checks"]:
        print(f"  parity w={c['workers']}: scan_max_rel_diff={c['scan_max_diff']:.2e}, preagg_max_rel_diff={c['preagg_max_diff']:.2e}")
    for m in fallbacks["modes"]:
        print(f"  fallback {m['mode']:18s}: passed={m['passed']} reasons={m['observed_reasons']} match_off={m['matches_off_plan_and_cost']}")
    for r in execs["cases"]:
        print(f"  exec {r['query']:8s} w={r['workers_guc']}: passed={r.get('passed')} ms={r.get('execution_ms')} gpu={r.get('gpu_nodes')} {r.get('providers')} launch={r.get('workers_launched')} dig={r.get('digest_match')}")
    return 0 if summary["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
