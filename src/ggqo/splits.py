"""数据划分：开发、标定、验证、最终测试，并强制测试集锁定。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SPLITS = ("dev", "cal", "val", "test")


def _payload(data: dict) -> dict:
    return {
        "seed": data["seed"],
        "ratios": data["ratios"],
        "splits": data["splits"],
    }


def load_splits(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    expect = hashlib.sha256(
        json.dumps(_payload(data), sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if data.get("sha256") != expect:
        raise ValueError("splits.json 校验和不匹配，文件可能被修改")
    return data


def split_of(data: dict, bench: str, query_id: str) -> str:
    table = data["splits"].get(bench, {})
    return table.get(str(query_id), "unassigned")


def assert_allowed(data: dict, bench: str, query_id: str, allow_test: bool = False) -> str:
    split = split_of(data, bench, query_id)
    if split == "test" and not allow_test:
        raise PermissionError(
            f"{bench} q{query_id} 属于最终测试集，阶段 2 不得执行；"
            "只有阶段 11 才能用 --allow-test 放行"
        )
    return split
