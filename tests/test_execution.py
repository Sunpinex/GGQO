"""本机执行入口、设备验收和测试集锁的回归检查。"""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ggqo import runner
from ggqo.__main__ import main
from ggqo.config import load_env
from ggqo.db import PsqlResult
from ggqo.plan import node_records, summarize
from ggqo.splits import assert_allowed

ARGS = [
    "--config", str(ROOT / "configs/local.yaml"), "--bench", "tpch",
    "--query-id", "6", "--sql", "SELECT 1",
]


class TestExecution(unittest.TestCase):
    def test_cli_checks_every_record(self):
        good = {
            "status": "ok", "constraints": {"match": True}, "fallback": {"signal": False},
        }
        failures = [
            {**good, "status": "timeout"},
            {**good, "constraints": {"match": False}},
            {**good, "fallback": {"signal": True}},
        ]
        for failed in failures:
            with self.subTest(failed=failed), redirect_stdout(io.StringIO()):
                with patch("ggqo.__main__.run_case", return_value=[failed, good]):
                    self.assertEqual(main(ARGS), 1)
        with patch("ggqo.__main__.run_case", return_value=[good]), redirect_stdout(io.StringIO()):
            self.assertEqual(main(ARGS), 0)

    def test_invalid_repetitions_do_not_run(self):
        for count in ("0", "-1"):
            with self.subTest(count=count), redirect_stderr(io.StringIO()):
                with patch("ggqo.__main__.run_case") as run:
                    with self.assertRaises(SystemExit) as result:
                        main([*ARGS, "--reps", count])
                    self.assertEqual(result.exception.code, 2)
                    run.assert_not_called()

    def test_existing_output_requires_append(self):
        good = {"status": "ok", "constraints": {"match": True}, "fallback": {"signal": False}}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "query.jsonl"
            path.write_text("已有记录\n", encoding="utf-8")
            with redirect_stderr(io.StringIO()), patch("ggqo.__main__.run_case") as run:
                with self.assertRaises(SystemExit) as result:
                    main([*ARGS, "--out", str(path)])
                self.assertEqual(result.exception.code, 2)
                run.assert_not_called()
            with redirect_stdout(io.StringIO()), patch("ggqo.__main__.run_case", return_value=[good]) as run:
                self.assertEqual(main([*ARGS, "--out", str(path), "--append"]), 0)
                self.assertEqual(run.call_args.kwargs["out_path"], path)
            self.assertEqual(path.read_text(encoding="utf-8"), "已有记录\n")

    def test_gpu_uses_executed_nodes_and_records_plan_features(self):
        plan = {
            "Node Type": "Custom Scan", "Custom Plan Provider": "GpuScan",
            "Actual Loops": 0, "Actual Rows": 0, "Plan Rows": 42, "Plan Width": 8,
        }
        summary = summarize(plan)
        self.assertEqual(summary["gpu_nodes"], 1)
        self.assertEqual(summary["gpu_executed_nodes"], 0)
        self.assertFalse(runner.check_constraints("gpu_on", summary)[0])
        plan["Actual Loops"] = 1
        self.assertTrue(runner.check_constraints("gpu_on", summarize(plan))[0])
        node = node_records(plan)[0]
        self.assertEqual(
            [node[key] for key in ("plan_rows", "plan_width", "actual_rows", "actual_loops")],
            [42, 8, 0, 1],
        )

    def test_test_set_lock_applies_to_numeric_aliases(self):
        split = {"splits": {"tpcds": {"91": "test"}}}
        for query_id in ("91", "q91", "Q091"):
            with self.subTest(query_id=query_id), self.assertRaises(PermissionError):
                assert_allowed(split, "tpcds", query_id)

    def test_failed_warmup_and_plan_fallback_are_reported(self):
        env = replace(load_env(ROOT / "configs/local.yaml"), warmup=True)
        plan = {
            "Node Type": "Custom Scan", "Custom Plan Provider": "GpuScan",
            "Actual Loops": 1, "Fallback-stats": "depth[0]=2",
        }
        timings = PsqlResult(0, "", "", 10.0)
        explain = [RuntimeError("预热失败"), ({"Plan": plan, "Execution Time": 1.0}, timings)]
        with patch.object(runner, "explain_json", side_effect=explain):
            with patch.object(runner, "result_digest", return_value=(1, 42, timings)):
                (record,) = runner.run_case(
                    env=env, env_fixed={}, splits={"splits": {}}, bench="tpch",
                    query_id="6", sql="SELECT 1", mode="gpu_on", reps=1,
                )
        self.assertEqual(record["cache"]["state"], "unknown")
        self.assertEqual(record["cache"]["warmup_error"], "预热失败")
        self.assertEqual(record["fallback"]["rows"], 2)
        self.assertFalse(runner.record_succeeded(record))
