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


def guc_prelude(gucs: dict, statement_timeout_s: int) -> list[str]:
    stmts = [f"SET statement_timeout = '{int(statement_timeout_s)}s'"]
    for key, value in gucs.items():
        if key == "statement_timeout":
            stmts.append(f"SET statement_timeout = '{value}'")
        else:
            stmts.append(f"SET {key} = {value}")
    return stmts
