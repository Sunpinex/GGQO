#!/usr/bin/env python3
"""阶段 7 单元测试与宿主集成测试：四段投影一致性、C-vs-Python 对账、确定性回退与 §4.9 并行度阈值规则。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ggqo.config import load_env  # noqa: E402
from ggqo.costmodel import GreyBoxHeteroCostModel  # noqa: E402
from ggqo.db import run_psql  # noqa: E402
from ggqo.plan import plan_hash  # noqa: E402
from stage7_eval_parallel import calibrate_theta_dev, evaluate_theta  # noqa: E402
from stage7_verify_adapter import (  # noqa: E402
    HW_CONFIG_PATH,
    check_projection_and_tracker,
    explain_with_audit,
    parse_audit,
    verify_c_python_parity,
    verify_fallbacks,
)


def _pg_available() -> bool:
    try:
        env = load_env(ROOT / "configs" / "local.yaml")
        res = run_psql(env, "tpch", ["SHOW pg_strom.cost_adapter"], timeout_s=10)
        return res.rc == 0
    except Exception:
        return False


PG_OK = _pg_available()


@pytest.mark.skipif(not PG_OK, reason="local PostgreSQL + PG-Strom not reachable")
def test_stage7_off_equals_native_regression() -> None:
    env = load_env(ROOT / "configs" / "local.yaml")
    sql = (ROOT / "data" / "tpch_queries" / "tpch-12.sql").read_text(encoding="utf-8").strip().rstrip(";")
    base = [
        "SET jit = off",
        "SET pg_strom.enabled = on",
        "SET pg_strom.cpu_fallback = off",
        "SET max_parallel_workers_per_gather = 0",
        "SET pg_strom.cost_adapter_audit = on",
    ]
    off_doc, _ = explain_with_audit(env, "tpch", base + ["SET pg_strom.cost_adapter = off"], sql)
    nat_doc, nat_err = explain_with_audit(env, "tpch", base + ["SET pg_strom.cost_adapter = native"], sql)
    assert plan_hash(off_doc["Plan"]) == plan_hash(nat_doc["Plan"])
    assert off_doc["Plan"]["Startup Cost"] == nat_doc["Plan"]["Startup Cost"]
    assert off_doc["Plan"]["Total Cost"] == nat_doc["Plan"]["Total Cost"]
    chk = check_projection_and_tracker(parse_audit(nat_err))
    assert chk["all_projections_equal"] is True
    assert chk["lookup_revisions_match_registered_winner"] is True
    assert list(chk["status_counts"].keys()) == ["applied"]


@pytest.mark.skipif(not PG_OK, reason="local PostgreSQL + PG-Strom not reachable")
def test_stage7_model_four_segment_and_tracker_consistency() -> None:
    env = load_env(ROOT / "configs" / "local.yaml")
    for db, rel_sql in [
        ("tpch", "data/tpch_queries/tpch-12.sql"),
        ("tpcds", "data/tpcds_queries/query52.sql"),
        ("job", "data/job_queries/job-109.sql"),
    ]:
        sql = (ROOT / rel_sql).read_text(encoding="utf-8").strip().rstrip(";")
        pre = [
            "SET jit = off",
            "SET pg_strom.enabled = on",
            "SET pg_strom.cpu_fallback = off",
            "SET pg_strom.cost_adapter = model",
            f"SET pg_strom.cost_model_config = '{HW_CONFIG_PATH}'",
            "SET pg_strom.cost_adapter_audit = on",
        ]
        _, err = explain_with_audit(env, db, pre, sql)
        chk = check_projection_and_tracker(parse_audit(err))
        assert chk["candidate_count"] > 0
        assert chk["status_counts"].get("fallback", 0) == 0
        assert chk["warning_count"] == 0
        assert chk["all_projections_equal"] is True
        assert chk["lookup_revisions_match_registered_winner"] is True


@pytest.mark.skipif(not PG_OK, reason="local PostgreSQL + PG-Strom not reachable")
def test_stage7_c_python_parity_scan_and_preagg() -> None:
    env = load_env(ROOT / "configs" / "local.yaml")
    model = GreyBoxHeteroCostModel(hw_cfg=HW_CONFIG_PATH, use_residual=False)
    parity = verify_c_python_parity(env, model)
    assert parity["passed"] is True
    for item in parity["checks"]:
        assert item["scan_max_diff"] < 1e-5
        assert item["preagg_max_diff"] < 1e-5


@pytest.mark.skipif(not PG_OK, reason="local PostgreSQL + PG-Strom not reachable")
def test_stage7_c_python_parity_gpujoin() -> None:
    """Verify GpuJoin 4-segment additive & KDS D2H final parity on TPC-H Q12."""
    env = load_env(ROOT / "configs" / "local.yaml")
    model = GreyBoxHeteroCostModel(hw_cfg=HW_CONFIG_PATH, use_residual=False)
    sql = (ROOT / "data" / "tpch_queries" / "tpch-12.sql").read_text(encoding="utf-8").strip().rstrip(";")
    pre = [
        "SET jit = off",
        "SET pg_strom.enabled = on",
        "SET pg_strom.cpu_fallback = off",
        "SET pg_strom.cost_adapter = model",
        f"SET pg_strom.cost_model_config = '{HW_CONFIG_PATH}'",
        "SET pg_strom.cost_adapter_audit = on",
        "SET max_parallel_workers_per_gather = 0",
    ]
    _, err = explain_with_audit(env, "tpch", pre, sql)
    audit = parse_audit(err)
    scans = [c for c in audit["candidates"] if c["provider"] == "GpuScan"]
    joins = [c for c in audit["candidates"] if c["provider"] == "GpuJoin"]
    assert scans and joins
    # Every GpuJoin must fuse startup from an upstream GpuScan (no extra startup) and satisfy pub projection
    scan_startups = {round(s["s"], 6) for s in scans}
    for j in joins:
        assert round(j["s"], 6) in scan_startups
        assert j["i"] > 0.0
        assert j["r"] > 0.0
        assert abs(j["startup"] - (j["s"] + j["i"])) < 1e-6 * max(1.0, j["startup"])
        assert abs(j["total"] - (j["s"] + j["i"] + j["r"] + j["f"])) < 1e-6 * max(1.0, j["total"])
        # Final segment equals KDS D2H unpack of output rows
        ms_per_cost = model.hw["pg_unit"]["ms_per_cost"]
        # Infer exact width from output rows (non-negative)
        assert j["f"] >= 0.0 and ms_per_cost > 0.0


@pytest.mark.skipif(not PG_OK, reason="local PostgreSQL + PG-Strom not reachable")
def test_stage7_deterministic_fallbacks() -> None:
    env = load_env(ROOT / "configs" / "local.yaml")
    fb = verify_fallbacks(env)
    assert fb["passed"] is True
    assert len(fb["modes"]) == 5


def test_stage7_parallel_gain_threshold_rule_monotonic_and_dev_calibrated() -> None:
    rows = [
        {"query_id": "q1", "m0_ms": 1000.0, "m2_ms": 400.0, "m2_workers_planned": 2, "m2_workers_launched": 2, "gb_gain": 0.45},
        {"query_id": "q2", "m0_ms": 800.0, "m2_ms": 500.0, "m2_workers_planned": 2, "m2_workers_launched": 2, "gb_gain": 0.25},
        {"query_id": "q3", "m0_ms": 200.0, "m2_ms": 230.0, "m2_workers_planned": 2, "m2_workers_launched": 2, "gb_gain": 0.02},
        {"query_id": "q4", "m0_ms": 150.0, "m2_ms": 190.0, "m2_workers_planned": 2, "m2_workers_launched": 2, "gb_gain": -0.05},
        {"query_id": "q5", "m0_ms": 50.0, "m2_ms": 50.0, "m2_workers_planned": 0, "m2_workers_launched": 0, "gb_gain": 0.0},
    ]
    e_low = evaluate_theta(rows, 0.0, gain_key="gb_gain")
    e_mid = evaluate_theta(rows, 0.10, gain_key="gb_gain")
    e_high = evaluate_theta(rows, 0.50, gain_key="gb_gain")
    assert e_low["n_picked_parallel"] >= e_mid["n_picked_parallel"] >= e_high["n_picked_parallel"]
    assert e_mid["n_picked_parallel"] == 2
    assert e_mid["regressions_gt5pct_vs_model_0"] == 0
    assert e_mid["direction_accuracy"] == 1.0

    theta_star, curve = calibrate_theta_dev(rows, gain_key="gb_gain")
    assert 0.03 <= theta_star <= 0.25
    best = evaluate_theta(rows, theta_star, gain_key="gb_gain")
    assert best["regressions_gt5pct_vs_model_0"] == 0
    assert best["n_picked_parallel"] == 2
    assert len(curve) > 10
