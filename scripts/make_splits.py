#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 configs/splits.json：按查询 ID 确定性划分，测试集锁定。"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261116
RATIOS = {"dev": 0.2, "cal": 0.4, "val": 0.2, "test": 0.2}
BENCHES = {"tpch": 22, "tpcds": 99, "job": 113}


def assign(bench: str, n: int) -> dict:
    rng = random.Random(f"{SEED}:{bench}")
    ids = list(range(1, n + 1))
    rng.shuffle(ids)
    if bench == "tpch":
        return {str(q): "dev" for q in ids}
    c1, c2, c3 = int(n * 0.2), int(n * 0.6), int(n * 0.8)
    out = {}
    for idx, q in enumerate(ids):
        split = "dev" if idx < c1 else "cal" if idx < c2 else "val" if idx < c3 else "test"
        out[str(q)] = split
    return out


def main() -> int:
    splits = {bench: assign(bench, n) for bench, n in BENCHES.items()}
    core = {"seed": SEED, "ratios": RATIOS, "splits": splits}
    sha = hashlib.sha256(
        json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload = {
        **core,
        "test_locked": True,
        "rule": "按查询 ID 确定性划分；同一查询 ID 跨规模保持同一划分；测试集锁定到阶段 11",
        "sha256": sha,
    }
    target = ROOT / "configs" / "splits.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    counts = {
        bench: {s: sum(1 for v in table.values() if v == s) for s in RATIOS}
        for bench, table in splits.items()
    }
    print("wrote", target)
    print("sha256", sha)
    print(json.dumps(counts, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
