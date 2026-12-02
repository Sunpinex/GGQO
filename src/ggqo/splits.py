"""数据划分：开发、标定、验证、最终测试，并强制测试集锁定。"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

SPLITS = ("dev", "cal", "val", "test")


def _payload(data: dict) -> dict:
    keys = ("seed", "ratios", "splits")
    payload = {key: data[key] for key in keys}
    payload.update({key: data[key] for key in ("families", "aliases") if key in data})
    return payload


def split_checksum(data: dict) -> str:
    return hashlib.sha256(
        json.dumps(_payload(data), sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def load_splits(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("sha256") != split_checksum(data):
        raise ValueError("splits.json 校验和不匹配，文件可能被修改")
    return data


def canonical_query_id(data: dict, bench: str, query_id: str) -> str:
    key = str(query_id).strip()
    stem = key.lower().removesuffix(".sql")
    alias = data.get("aliases", {}).get(bench, {}).get(stem)
    if alias is not None:
        return alias
    patterns = {
        "tpch": r"(?:q|tpch-)?([0-9]+)",
        "tpcds": r"(?:q|query)?([0-9]+)(?:_(?:ansi|pg))?",
        "job": r"(?:q|job-)?([0-9]+)",
    }
    numeric_id = re.fullmatch(patterns.get(bench, r"q?([0-9]+)"), stem)
    if numeric_id:
        return numeric_id.group(1).lstrip("0") or "0"
    return key


def split_of(data: dict, bench: str, query_id: str) -> str:
    table = data["splits"].get(bench, {})
    return table.get(canonical_query_id(data, bench, query_id),
                     table.get(str(query_id).strip(), "unassigned"))


def assert_allowed(data: dict, bench: str, query_id: str, allow_test: bool = False) -> str:
    split = split_of(data, bench, query_id)
    if split == "test" and not allow_test:
        raise PermissionError(
            f"{bench} {query_id} 属于最终测试集；"
            "只有阶段 11 才能用 --allow-test 放行"
        )
    return split
