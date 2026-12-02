"""环境与运行配置加载。"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Env:
    """固定环境与执行参数。"""

    config_path: str
    repo_root: str
    psql: str
    port: int
    databases: dict
    statement_timeout_s: int
    reps: int
    warmup: bool
    host: str | None = None
    user: str | None = None
    env_fixed_path: Path | None = None


def load_env(config_path: str | Path) -> Env:
    p = Path(config_path).resolve()
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    pg = data.get("postgres", {})
    prefix = pg.get("prefix") or data.get("conda", {}).get("prefix")
    psql = str(Path(prefix) / "bin" / "psql") if prefix else "psql"
    execution = data.get("execution", {})
    environment = data.get("environment")
    metadata = environment.get("metadata") if isinstance(environment, dict) else None
    return Env(
        config_path=str(p),
        repo_root=str(p.parent.parent),
        psql=psql,
        port=int(pg.get("port", 5433)),
        databases=dict(pg.get("databases", {})),
        statement_timeout_s=int(execution.get("statement_timeout_s", 120)),
        reps=int(execution.get("reps", 3)),
        warmup=bool(execution.get("warmup", True)),
        host=pg.get("host") or None,
        user=pg.get("user") or None,
        env_fixed_path=p.parent / metadata if metadata else None,
    )


def load_env_fixed(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def setting_enabled(gucs: dict, name: str) -> bool:
    value = str(gucs.get(name, "")).strip().strip("'\"").lower()
    return value in {"on", "1", "t", "tr", "tru", "true", "y", "ye", "yes"}


def exact_join_order_requested(gucs: dict) -> bool:
    return setting_enabled(gucs, "pg_strom.device_map_exact_join_order")


def guc_prelude(gucs: dict, statement_timeout_s: int) -> list[str]:
    stmts = [f"SET statement_timeout = '{int(statement_timeout_s)}s'"]
    required = {}
    if "pg_strom.device_map" in gucs:
        required["pg_strom.device_map"] = "当前 PG-Strom 未安装 GGQO 算子设备指派补丁"
    if exact_join_order_requested(gucs):
        required["pg_strom.device_map_exact_join_order"] = "当前 PG-Strom 未安装 GGQO 限定连接搜索补丁"
    for setting in ("pg_strom.device_map_audit", "pg_strom.device_map_hard_prune"):
        if setting_enabled(gucs, setting):
            required[setting] = f"当前 PG-Strom 缺少设置 {setting}"
    for setting, message in required.items():
        stmts.append(
            "DO $$ BEGIN "
            "IF NOT EXISTS (SELECT FROM pg_catalog.pg_settings "
            f"WHERE name = '{setting}') THEN "
            f"RAISE EXCEPTION '{message}'; "
            "END IF; END $$"
        )
    for key, value in gucs.items():
        if key == "statement_timeout":
            stmts.append(f"SET statement_timeout = '{value}'")
        else:
            stmts.append(f"SET {key} = {value}")
    return stmts
