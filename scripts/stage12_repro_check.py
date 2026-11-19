#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 12：复现检查脚本。

默认跑轻量命令并比对确定性结果；--full 追加重型命令（耗时数分钟到数十分钟）。
运行前备份 results/ 与 configs/，结束后恢复。
结果：results/stage12/repro_record.json
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/xsy/GGQO/repo")
PY = "/home/xsy/.conda/envs/ggqo/bin/python"
BACKUP = Path("/tmp/repro_check_backup")
MAX_TIMEOUT = 3600

LIGHT = [
    ("stage6_residual", [PY, "scripts/stage6_residual.py"]),
    ("stage6_holdout", [PY, "scripts/stage6_holdout.py"]),
    ("stage8_decode", [PY, "scripts/stage8_decode_tests.py"]),
    ("stage8_gradient", [PY, "scripts/stage8_gradient_check.py"]),
    ("stage7_run", [PY, "scripts/stage7_run.py", "--queries", "1,3",
                    "--reps", "1", "--out", "/tmp/repro_entry_runs.json"]),
    ("stage9_subgraph", [PY, "scripts/stage9_subgraph_ref.py"]),
    ("stage10_four", [PY, "scripts/stage10_four_systems.py"]),
    ("stage4_smoke", [PY, "scripts/stage4_smoke.py"]),
]
HEAVY = [
    ("stage4_paired_gap", [PY, "scripts/stage4_paired_gap.py"]),
    ("stage11b_joint", [PY, "scripts/stage11b_joint.py"]),
    ("stage11_grid_eval", [PY, "scripts/stage11_grid_eval.py"]),
]
COMPARE = [
    "stage9/subgraph_ref.json",
    "stage10/four_systems.json",
    "stage6/residual.json",
    "stage8/gradient.json",
    "stage8/decode_tests.json",
]
IGNORE = {"training_ms", "secs", "ms", "time_ms"}


def strip(obj):
    if isinstance(obj, dict):
        return {k: strip(v) for k, v in obj.items() if k not in IGNORE}
    if isinstance(obj, list):
        return [strip(v) for v in obj]
    return obj


def main() -> int:
    full = "--full" in sys.argv
    env_check = subprocess.run(
        [PY, "-c", "import sys; sys.path.insert(0,'src'); from ggqo.config import load_env; "
         "from ggqo.db import run_psql; e=load_env('configs/server.yaml'); "
         "print(run_psql(e,'tpch',['show server_version']).out.strip())"],
        cwd=ROOT, capture_output=True, text=True)
    if BACKUP.exists():
        shutil.rmtree(BACKUP)
    BACKUP.mkdir(parents=True)
    shutil.copytree(ROOT / "results", BACKUP / "results")
    shutil.copytree(ROOT / "configs", BACKUP / "configs")

    record = {"python": PY, "full": full,
              "env": {"rc": env_check.returncode,
                      "server_version": env_check.stdout.strip().splitlines()[-1]
                      if env_check.stdout.strip() else None},
              "runs": [], "compare": []}
    for name, cmd in LIGHT + (HEAVY if full else []):
        t0 = time.monotonic()
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                              timeout=MAX_TIMEOUT)
        secs = round(time.monotonic() - t0, 1)
        record["runs"].append({"name": name, "rc": proc.returncode, "secs": secs,
                               "stderr_tail": proc.stderr.strip().splitlines()[-1:]
                               if proc.returncode else []})
        print(name, "rc=", proc.returncode, "secs=", secs, flush=True)

    for rel in COMPARE:
        new = ROOT / "results" / rel
        old = BACKUP / "results" / rel
        if not new.exists() or not old.exists():
            record["compare"].append({"file": rel, "status": "missing"})
            continue
        same = strip(json.loads(new.read_text())) == strip(json.loads(old.read_text()))
        record["compare"].append({"file": rel, "status": "same" if same else "diff"})

    shutil.copytree(BACKUP / "results", ROOT / "results", dirs_exist_ok=True)
    shutil.copytree(BACKUP / "configs", ROOT / "configs", dirs_exist_ok=True)
    out = ROOT / "results/stage12"
    out.mkdir(parents=True, exist_ok=True)
    (out / "repro_record.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(record["compare"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
