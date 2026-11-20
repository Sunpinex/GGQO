#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 8 组：复现检查。检查环境、运行单元测试，并核对八组实验的结果文件。

结果写入 results/exp8_summary/repro_record.json。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

EXPECTED = {
    "exp1_structure_gap": ["paired_gap.json", "tuning_summary.json", "tuning.jsonl"],
    "exp2_cost_model": ["microbench.json", "transfer.json", "parallel.json", "parallel_fit.json",
                        "memory.json", "peak_memory.json", "peak_sampled.json",
                        "concurrency_model.json", "solver.json", "cache.json", "scaling.json",
                        "pinned_verify.json", "pinned_onegpu.json", "residual.json", "holdout.json"],
    "exp3_injection": ["units.json", "candidates.json", "subpath.json", "parallel_repeat.json",
                       "entry_runs.json", "gain_rule.json"],
    "exp4_joint_search": ["joint.json"],
    "exp5_direction": ["direction_labels_v2.json", "label_stats.json", "separation.json",
                       "four_variants.json", "backbone.json", "four_systems.json",
                       "job_eval.json", "active_sampling.json", "tpcds_eval.json"],
    "exp6_independent": ["tpcds_graphs.json", "tpcds_inventory.json", "independent_candidates.json",
                         "tpcds_eval_independent.json", "independent_validation.json"],
    "exp7_grid": ["grid_pilot.json", "grid_eval_independent.json"],
    "exp8_summary": ["summary.json"],
}


def main() -> int:
    record: dict = {"env": {}, "tests": {}, "results": {}}

    code = ("import sys; sys.path.insert(0, 'src'); "
            "from ggqo.db import run_psql; from ggqo.config import load_env; "
            "e=load_env('configs/server.yaml'); "
            "print(run_psql(e,'tpch',['show server_version']).out.strip())")
    env = subprocess.run([PY, "-c", code], cwd=ROOT, capture_output=True, text=True)
    record["env"] = {"rc": env.returncode, "server_version": env.stdout.strip() or None,
                     "stderr": env.stderr.strip()[-200:]}

    t = subprocess.run([PY, "-m", "unittest", "discover", "-s", "tests"],
                       cwd=ROOT, capture_output=True, text=True)
    record["tests"] = {"rc": t.returncode,
                       "tail": (t.stderr or t.stdout).strip().splitlines()[-2:]}

    ok = True
    for exp, files in EXPECTED.items():
        dirpath = ROOT / "results" / exp
        missing = [f for f in files if not (dirpath / f).exists()]
        record["results"][exp] = {"present": len(files) - len(missing),
                                  "expected": len(files), "missing": missing}
        ok = ok and not missing

    out = ROOT / "results/exp8_summary"
    out.mkdir(parents=True, exist_ok=True)
    (out / "repro_record.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=1))
    return 0 if (env.returncode == 0 and t.returncode == 0 and ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
