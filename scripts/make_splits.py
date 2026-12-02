#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按查询家族生成确定性划分，保留测试集锁。"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.splits import split_checksum  # noqa: E402

SEED = 20261116
RATIOS = {"dev": 0.2, "cal": 0.4, "val": 0.2, "test": 0.2}
BENCHES = {"tpch": 22, "tpcds": 99, "job": 113}


def job_families() -> tuple[dict[str, str], dict[str, str]]:
    families = {}
    aliases = {}
    with (ROOT / "data/job_queries/query_ids.tsv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            query = re.fullmatch(r"job-(\d+)\.sql", row["ggqo_query"])
            source = re.fullmatch(r"([1-9]\d*)[a-z]\.sql", row["source_query"])
            if not query or not source:
                raise ValueError("JOB 编号对照的文件名格式有误")
            query_id = str(int(query[1]))
            alias = Path(row["source_query"]).stem
            if query_id in families or alias in aliases:
                raise ValueError("JOB 编号对照含有重复查询")
            families[query_id] = source[1]
            aliases[alias] = query_id
    if set(families) != {str(query) for query in range(1, BENCHES["job"] + 1)}:
        raise ValueError("JOB 编号对照须覆盖全部 113 条查询")
    return families, aliases


def assign(bench: str, families: dict[str, str]) -> dict[str, str]:
    rng = random.Random(f"{SEED}:{bench}")
    if bench == "tpch":
        return dict.fromkeys(families, "dev")

    groups = sorted(set(families.values()), key=int)
    # JOB 014 已用于本机开发，其整个家族固定在开发集。
    development = [families["14"]] if bench == "job" else []
    groups = [family for family in groups if family not in development]
    rng.shuffle(groups)
    groups = development + groups
    n = len(groups)
    c1, c2, c3 = int(n * 0.2), int(n * 0.6), int(n * 0.8)
    assignments = {}
    for idx, family in enumerate(groups):
        split = "dev" if idx < c1 else "cal" if idx < c2 else "val" if idx < c3 else "test"
        assignments[family] = split
    return {query: assignments[family] for query, family in families.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="写入新的划分文件")
    args = parser.parse_args(argv)
    try:
        families = {bench: {str(q): str(q) for q in range(1, n + 1)}
                    for bench, n in BENCHES.items() if bench != "job"}
        families["job"], aliases = job_families()
        splits = {bench: assign(bench, groups) for bench, groups in families.items()}
        payload = {
            "seed": SEED,
            "ratios": RATIOS,
            "splits": splits,
            "families": families,
            "aliases": {"job": aliases},
            "test_locked": True,
            "rule": "同一查询家族及其不同规模的版本保持同一划分，最终测试集锁定到阶段 11",
        }
        payload["sha256"] = split_checksum(payload)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    counts = {
        bench: {s: sum(1 for v in table.values() if v == s) for s in RATIOS}
        for bench, table in splits.items()
    }
    print("wrote", args.out)
    print("sha256", payload["sha256"])
    print(json.dumps(counts, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
