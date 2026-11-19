# -*- coding: utf-8 -*-
"""基础测试：包导入、代价模型数值性质与解码合法性。不依赖数据库。"""
import sys
import unittest
from pathlib import Path

import numpy as np

# 未执行 pip install -e . 时，允许直接从 src 导入
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import ggqo  # noqa: E402
from ggqo import costmodel, representation  # noqa: E402


class TestPackage(unittest.TestCase):
    def test_version(self):
        self.assertIsInstance(ggqo.__version__, str)

    def test_modules_importable(self):
        from ggqo import (costmodel, estimator, labels, plan, record,
                          representation, search)
        self.assertTrue(all([costmodel, estimator, labels, plan, record,
                             representation, search]))

    def test_yaml_dependent_modules(self):
        import importlib.util
        if importlib.util.find_spec("yaml") is None:
            self.skipTest("PyYAML 未安装")
        from ggqo import config, db, runner, splits
        self.assertTrue(all([config, db, runner, splits]))


class TestCostModel(unittest.TestCase):
    def test_gpu_scan_monotonic(self):
        self.assertLess(costmodel.scan_ms("gpu", 1_000), costmodel.scan_ms("gpu", 1_000_000))

    def test_cpu_scan_linear(self):
        delta = costmodel.scan_ms("cpu", 2_000_000) - costmodel.scan_ms("cpu", 1_000_000)
        self.assertAlmostEqual(delta, costmodel.SCAN["cpu"]["ms_per_mrow"], places=6)

    def test_join_monotonic(self):
        self.assertLess(costmodel.join_ms(1 << 20), costmodel.join_ms(64 << 20))

    def test_pinned_trigger(self):
        hit = costmodel.pinned_plan(20 << 20, threshold_mib=16, partition_mib=1024, n_gpus=1)
        miss = costmodel.pinned_plan(1 << 20, threshold_mib=16, partition_mib=1024, n_gpus=1)
        self.assertTrue(hit["triggered"])
        self.assertFalse(miss["triggered"])

    def test_pg_unit_roundtrip(self):
        self.assertAlmostEqual(costmodel.pg_to_ms(costmodel.ms_to_pg(100.0)), 100.0, places=9)


class TestDecode(unittest.TestCase):
    def _solution(self, n=3):
        adj = np.zeros((n, n))
        for i in range(n - 1):
            adj[i, i + 1] = adj[i + 1, i] = 1.0
        return representation.Solution(
            adjacency=adj,
            device=np.ones(n),
            algo_gpu=np.tile([1.0, 0.0], (n, 1)),
            algo_cpu=np.tile([1.0, 0.0, 0.0], (n, 1)),
            direction=np.zeros(n),
            residency=np.ones(n),
            parallel=representation.worker_one_hot(0),
        )

    def test_chain_decodes_legal(self):
        graph = representation.QueryGraph(
            ["a", "b", "c"],
            {(0, 1): "a.k = b.k", (1, 2): "b.k = c.k"},
        )
        result = representation.decode(graph, self._solution())
        self.assertTrue(result["legal"], result.get("problems"))
        self.assertEqual(sorted(result["order"]), ["a", "b", "c"])

    def test_unknown_join_type_rejected(self):
        graph = representation.QueryGraph(
            ["a", "b"],
            {(0, 1): "a.k = b.k"},
            join_types={(0, 1): "semi"},
        )
        result = representation.decode(graph, self._solution(2))
        self.assertFalse(result["legal"])


if __name__ == "__main__":
    unittest.main()
