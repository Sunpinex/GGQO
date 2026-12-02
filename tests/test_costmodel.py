# -*- coding: utf-8 -*-
"""阶段 6 单元测试：逐积木手算对账、可微性与真实计划树验证。"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.costmodel import (  # noqa: E402
    GreyBoxHeteroCostModel,
    extract_plan_ir,
    load_hardware_config,
)


class TestBlock1Operators(unittest.TestCase):
    def setUp(self):
        self.hw = load_hardware_config()
        self.model = GreyBoxHeteroCostModel(self.hw, use_residual=False)

    def test_smooth_max_scale_consistent_and_differentiable(self):
        for scale in (0.05, 5.0, 500.0, 50000.0):
            a = torch.tensor(scale, requires_grad=True)
            b = torch.tensor(scale * 0.5, requires_grad=True)
            out = self.model.smooth_max(a, b)
            rel_err = abs(float(out.item()) - scale) / scale
            self.assertLess(rel_err, 0.01)
            out.backward()
            self.assertTrue(torch.isfinite(a.grad) and torch.isfinite(b.grad))
            self.assertGreater(float(a.grad.item()), 0.9)

    def test_scan_cache_does_not_shrink_startup_and_zero_rows_finite(self):
        # 0 行数时梯度有限且精确接近固定启动延迟
        rows = torch.tensor(0.0, requires_grad=True)
        t_gpu_miss = self.model.op_scan_ms(rows, 32.0, 1.0, cache_hit=0.0)
        t_gpu_hit = self.model.op_scan_ms(rows, 32.0, 1.0, cache_hit=1.0)
        self.assertAlmostEqual(
            float(t_gpu_miss.item()), self.hw["scan"]["gpu_scan_startup_ms"], places=3,
        )
        self.assertAlmostEqual(
            float(t_gpu_hit.item()), self.hw["scan"]["gpu_scan_startup_ms"], places=3,
        )
        t_gpu_miss.backward()
        self.assertTrue(torch.isfinite(rows.grad))

        # 宽表比窄表更慢（屋顶线宽度敏感性）
        t_narrow = self.model.op_scan_ms(1_000_000.0, 4.0, 0.0)
        t_wide = self.model.op_scan_ms(1_000_000.0, 512.0, 0.0)
        self.assertGreater(float(t_wide.item()), float(t_narrow.item()))

    def test_cpu_join_excludes_gpu_startup_and_responds_to_probe_and_out(self):
        # 极小 CPU 连接不应包含 GPU 启动延迟（旧代码错误地计入了 98.29 ms）
        t_tiny_cpu = self.model.op_join_ms(1024.0, 1024.0, 1024.0, q=0.0)
        self.assertLess(float(t_tiny_cpu.item()), 1.0)

        # 相同 build 字节，probe 增大时 CPU 连接耗时必须明显上升
        t_small_probe = self.model.op_join_ms(10e6, 1e6, 1e6, q=0.0)
        t_large_probe = self.model.op_join_ms(10e6, 200e6, 1e6, q=0.0)
        self.assertGreater(float(t_large_probe.item()), float(t_small_probe.item()) * 5.0)

        # 输出物化字节增大时耗时单调上升
        t_small_out = self.model.op_join_ms(10e6, 10e6, 1e6, q=0.0)
        t_large_out = self.model.op_join_ms(10e6, 10e6, 200e6, q=0.0)
        self.assertGreater(float(t_large_out.item()), float(t_small_out.item()))

    def test_gpu_four_segments_match_stage7_contract(self):
        seg_join = self.model.gpu_cost_segments(
            "join", input_rows=1e6, inner_bytes=50e6, probe_bytes=100e6,
            output_rows=5e5, output_width=32.0, to_cpu=1.0, fused_into_parent=0.0,
        )
        self.assertAlmostEqual(
            float((seg_join["startup_ms"] + seg_join["inner_ms"]).item()),
            float(seg_join["public_startup_ms"].item()), places=5,
        )
        self.assertAlmostEqual(
            float((seg_join["startup_ms"] + seg_join["inner_ms"] + seg_join["run_ms"] + seg_join["final_ms"]).item()),
            float(seg_join["total_ms"].item()), places=5,
        )
        # 融合进上层 GPU 算子后，final 回传解包耗时必须归零
        seg_fused = self.model.gpu_cost_segments(
            "join", input_rows=1e6, inner_bytes=50e6, probe_bytes=100e6,
            output_rows=5e5, output_width=32.0, to_cpu=1.0, fused_into_parent=1.0,
        )
        self.assertAlmostEqual(float(seg_fused["final_ms"].item()), 0.0, places=6)
        self.assertGreater(float(seg_join["final_ms"].item()), 20.0)

    def test_nested_loop_indexed_vs_materialized_quadratic(self):
        q_in = torch.tensor(0.5, requires_grad=True)
        t_nl = self.model.op_nested_loop_ms(
            outer_rows=5000.0, inner_rows=100_000.0, inner_bytes=3_000_000.0,
            q_inner=q_in, is_indexed_cpu=True, indexed_match_rows=2.0,
        )
        t_idx = self.model.op_nested_loop_ms(
            outer_rows=5000.0, inner_rows=100_000.0, inner_bytes=3_000_000.0,
            q_inner=0.0, is_indexed_cpu=True, indexed_match_rows=2.0,
        )
        t_mat = self.model.op_nested_loop_ms(
            outer_rows=5000.0, inner_rows=100_000.0, inner_bytes=3_000_000.0,
            q_inner=1.0, is_indexed_cpu=True, indexed_match_rows=2.0,
        )
        # 5000 * 100,000 = 5e8 次物化重扫远超 5000 次索引探查（每次 2 行）
        self.assertGreater(float(t_mat.item()), float(t_idx.item()) * 100.0)
        t_nl.backward()
        # 梯度强烈指向降低 q_inner（把参数化索引内表留在 CPU）
        self.assertGreater(float(q_in.grad.item()), 1000.0)


class TestBlock2And3TransferFusion(unittest.TestCase):
    def setUp(self):
        self.model = GreyBoxHeteroCostModel(use_residual=False)

    def test_same_device_transfer_exact_zero(self):
        for q in (0.0, 0.37, 1.0):
            t_x = self.model.edge_transfer_ms(100e6, 2_000_000.0, q, q, f_uv=0.0)
            self.assertEqual(float(t_x.item()), 0.0)

    def test_cross_device_h2d_vs_d2h_and_residency(self):
        t_h2d = self.model.edge_transfer_ms(100e6, 2_000_000.0, 0.0, 1.0, f_uv=0.0, residency_u=0.0)
        t_h2d_cached = self.model.edge_transfer_ms(100e6, 2_000_000.0, 0.0, 1.0, f_uv=0.0, residency_u=1.0)
        t_d2h = self.model.edge_transfer_ms(100e6, 2_000_000.0, 1.0, 0.0, f_uv=0.0)
        # 100 MB / 14.04 MB/ms ≈ 7.12 ms
        self.assertAlmostEqual(float(t_h2d.item()), 100e6 / self.model.hw["pcie"]["h2d_b_per_ms"], delta=0.2)
        self.assertAlmostEqual(float(t_h2d_cached.item()), 0.0, places=3)
        # D2H 包含 KDS 主机元组解包，明显高于纯 H2D 带宽时间
        self.assertGreater(float(t_d2h.item()), float(t_h2d.item()) * 5.0)

    def test_fusion_discounts_edge_when_both_on_gpu(self):
        q_u = torch.tensor(0.8, requires_grad=True)
        q_v = torch.tensor(0.6, requires_grad=True)
        f_uv = torch.tensor(1.0, requires_grad=True)
        t_unfused = self.model.edge_transfer_ms(50e6, 1e6, q_u, q_v, 0.0)
        t_fused = self.model.edge_transfer_ms(50e6, 1e6, q_u, q_v, f_uv)
        self.assertLess(float(t_fused.item()), float(t_unfused.item()))
        t_fused.backward()
        self.assertTrue(all(torch.isfinite(x.grad) for x in (q_u, q_v, f_uv)))


class TestBlock4MemoryAndPinned(unittest.TestCase):
    def setUp(self):
        self.model = GreyBoxHeteroCostModel(use_residual=False)

    def test_pinned_off_zero_multipass_and_on_step(self):
        t_off = self.model.pinned_multipass_ms(1500.0, 200.0, 1.0, pinned_threshold_mib=0.0)
        self.assertEqual(float(t_off.item()), 0.0)

        t_1part = self.model.pinned_multipass_ms(500.0, 200.0, 1.0, pinned_threshold_mib=1.0, partition_mib=1024.0)
        t_2part = self.model.pinned_multipass_ms(1500.0, 200.0, 1.0, pinned_threshold_mib=1.0, partition_mib=1024.0)
        self.assertLess(float(t_1part.item()), 5.0)
        self.assertGreater(float(t_2part.item()), 250.0)

    def test_mem_barrier_exact_zero_below_cap_and_discrete_verification(self):
        cap = float(self.model.hw["memory"]["vram_cap_mib"])
        pen_ok, alpha_ok = self.model.mem_barrier_ms(cap - 500.0, conformal=False)
        self.assertEqual(float(pen_ok.item()), 0.0)
        self.assertEqual(float(alpha_ok.item()), 1.0)

        over = torch.tensor(cap + 500.0, requires_grad=True)
        pen_over, alpha_conf = self.model.mem_barrier_ms(over, conformal=True)
        self.assertGreater(float(pen_over.item()), 0.0)
        self.assertGreater(float(alpha_conf.item()), 1.0)
        pen_over.backward()
        self.assertGreater(float(over.grad.item()), 0.0)

        # 精确 ceil 分区校验：单卡常规拒绝 2 分区，单卡两分区补丁允许 2 分区但拒绝 3 分区
        chk_default = self.model.verify_discrete_memory(
            [3500.0], [1500 * 1024 * 1024], pinned_threshold_mib=1.0, single_gpu_multipass=False,
        )
        self.assertFalse(chk_default["safe"])
        self.assertEqual(chk_default["pinned_details"][0]["partitions"], 2)
        self.assertEqual(chk_default["pinned_details"][0]["rescans"], 2)

        chk_patch = self.model.verify_discrete_memory(
            [3500.0], [1500 * 1024 * 1024], pinned_threshold_mib=1.0, single_gpu_multipass=True,
        )
        self.assertTrue(chk_patch["safe"])

        chk_3part = self.model.verify_discrete_memory(
            [3500.0], [2500 * 1024 * 1024], pinned_threshold_mib=1.0, single_gpu_multipass=True,
        )
        self.assertFalse(chk_3part["safe"])
        self.assertEqual(chk_3part["pinned_details"][0]["partitions"], 3)


class TestBlock5Concurrency(unittest.TestCase):
    def setUp(self):
        self.model = GreyBoxHeteroCostModel(use_residual=False)

    def test_single_task_multiplier_exact_one(self):
        m_gpu = self.model.concurrency_multiplier(1.0, 0.0, 1.0)
        m_cpu = self.model.concurrency_multiplier(0.0, 1.0, 0.0)
        self.assertEqual(float(m_gpu.item()), 1.0)
        self.assertEqual(float(m_cpu.item()), 1.0)

    def test_fixed_point_converges_and_makespan_below_naive_sum(self):
        iso = torch.tensor([500.0, 500.0, 500.0], requires_grad=True)
        g_loads = torch.tensor([1.0, 1.0, 1.0])
        c_loads = torch.tensor([0.0, 0.0, 0.0])
        q_vec = torch.tensor([1.0, 1.0, 1.0])
        res = self.model.solve_concurrency_fixed_point(
            iso, g_loads, c_loads, q_vec, differentiable=True,
        )
        self.assertTrue(res["converged"])
        self.assertFalse(res["fallback_used"])
        self.assertGreater(float(res["multipliers"][0].item()), 1.2)
        # 3 个并发查询的 makespan 必须大于单查询耗时但远小于简单相加 3 * 500 = 1500（不把并发时间简单相加）
        # 当 3 个查询放大 1.5x 时单查询 ~750ms < 3 * 500 = 1500ms
        self.assertGreater(float(res["makespan_ms"].item()), 500.0)
        self.assertLess(float(res["makespan_ms"].item()), 1200.0)
        res["makespan_ms"].backward()
        self.assertTrue(torch.all(torch.isfinite(iso.grad)))

    def test_non_convergence_triggers_deterministic_fallback(self):
        iso = torch.tensor([500.0, 200.0])
        res = self.model.solve_concurrency_fixed_point(
            iso, torch.tensor([1.0, 1.0]), torch.zeros(2), torch.ones(2),
            max_iter=1, tol=1e-12, differentiable=False,
        )
        self.assertFalse(res["converged"])
        self.assertTrue(res["fallback_used"])


class TestResidualAndRealPlanIR(unittest.TestCase):
    def setUp(self):
        self.model = GreyBoxHeteroCostModel(use_residual=True)

    def test_zero_init_residual_matches_whitebox_and_bounded(self):
        # 参数量恰好为 14*32 + 32 + 32*1 + 1 = 513
        n_params = sum(p.numel() for p in self.model.residual_mlp.parameters())
        self.assertEqual(n_params, 513)

        w = torch.tensor(100.0)
        f = torch.randn(14)
        self.assertAlmostEqual(float(self.model(w, f).item()), 100.0, places=5)

        # 极端权重下仍严格被 0.3 * tanh 锁死在 [70, 130]
        with torch.no_grad():
            for p in self.model.residual_mlp.parameters():
                p.fill_(100.0)
        out_hi = float(self.model(w, torch.ones(14) * 10.0).item())
        self.assertLessEqual(out_hi, 130.0 + 1e-4)
        self.assertGreaterEqual(out_hi, 70.0 - 1e-4)

    def test_real_frozen_explain_plan_soft_and_hard_eval(self):
        cpu_ref = ROOT / "results" / "stage5" / "frozen" / "cpu-reference.jsonl"
        if not cpu_ref.exists():
            self.skipTest("冻结 cpu-reference.jsonl 不存在")
        with cpu_ref.open(encoding="utf-8") as fh:
            rec = json.loads(fh.readline())
        ir = extract_plan_ir(rec["actual"]["plan"], bench=rec["query"]["bench"], card_source="plan")
        q = torch.tensor([op["q_init"] for op in ir["ops"]], dtype=torch.float32, requires_grad=True)
        soft = self.model.evaluate_soft(ir, q_override=q)
        hard = self.model.evaluate_hard(ir)
        self.assertGreater(float(soft["total_ms"].item()), 0.0)
        self.assertTrue(hard["discrete_check"]["safe"])
        soft["total_ms"].backward()
        self.assertTrue(torch.all(torch.isfinite(q.grad)))

    def test_soft_vs_hard_catches_fractional_vram_trap(self):
        # 构造两个各占 4000 MiB 的 GPU 算子：连续 q=0.55 时软显存貌似安全，离散化为 1 后触发硬显存越界
        synthetic_ir = {
            "schema": "ggqo.plan-ir.v1",
            "bench": "tpch",
            "card_source": "plan",
            "root_idx": 1,
            "max_workers": 0,
            "pinned_threshold_mib": 0.0,
            "single_gpu_multipass": False,
            "ops": [
                {
                    "idx": 0, "node_id": "0.0", "kind": "gpu_join", "node_type": "Custom Scan",
                    "provider": "GpuJoin", "device": "gpu", "q_init": 1.0, "relation": "lineitem",
                    "parallel_aware": False, "workers": 0, "under_parallel": False,
                    "scan_rows": 1e5, "scan_width": 32.0, "out_rows": 1e5, "out_width": 32.0,
                    "loops": 1.0, "executed": True, "children": [], "inner_children": [],
                    "cpu_outer": False, "join_depth": 1, "build_bytes": 3800 * (1024 ** 2),
                    "cache_hit": 0.0, "nl_inner_mode": None, "memoize_hit_ratio": 0.5,
                },
                {
                    "idx": 1, "node_id": "0", "kind": "gpu_join", "node_type": "Custom Scan",
                    "provider": "GpuJoin", "device": "gpu", "q_init": 1.0, "relation": "orders",
                    "parallel_aware": False, "workers": 0, "under_parallel": False,
                    "scan_rows": 1e5, "scan_width": 32.0, "out_rows": 1e4, "out_width": 32.0,
                    "loops": 1.0, "executed": True, "children": [0], "inner_children": [0],
                    "cpu_outer": False, "join_depth": 1, "build_bytes": 3800 * (1024 ** 2),
                    "cache_hit": 0.0, "nl_inner_mode": None, "memoize_hit_ratio": 0.5,
                },
            ],
            "edges": [
                {"src": 0, "dst": 1, "edge_rows": 1e5, "edge_bytes": 5.6e6,
                 "f_init": 0.0, "residency_src": 0.0, "is_cpu_outer_to_gpu": False},
            ],
        }
        q_mid = torch.tensor([0.55, 0.55])
        soft = self.model.evaluate_soft(synthetic_ir, q_override=q_mid)
        hard = self.model.evaluate_hard(synthetic_ir, q_override=q_mid)
        # 软显存 < vram_hard_mib，而硬复核精确检出 > 9600 MiB 超出 7900 MiB 硬上限
        self.assertLess(float(soft["peak_vram_mib"].item()), self.model.hw["memory"]["vram_hard_mib"])
        self.assertFalse(hard["discrete_check"]["safe"])
        self.assertGreater(hard["discrete_check"]["exact_peak_mib"], self.model.hw["memory"]["vram_hard_mib"])


if __name__ == "__main__":
    unittest.main()
