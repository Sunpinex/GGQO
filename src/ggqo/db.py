"""psql 执行封装：统一超时、错误与耗时记录。"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from dataclasses import dataclass


@dataclass
class PsqlResult:
    rc: int
    out: str
    err: str
    elapsed_ms: float


def run_psql(env, db: str, statements: list[str], timeout_s: float | None = None) -> PsqlResult:
    cmd = [
        env.psql, "-X", "-q", "-A", "-t",
        "-v", "ON_ERROR_STOP=1",
        "-p", str(env.port),
        "-d", db,
    ]
    if env.host:
        cmd += ["-h", env.host]
    if env.user:
        cmd += ["-U", env.user]
    for stmt in statements:
        cmd += ["-c", stmt]

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True,
            timeout=timeout_s or (env.statement_timeout_s + 30),
        )
        elapsed = (time.monotonic() - t0) * 1000
        return PsqlResult(proc.returncode, proc.stdout, proc.stderr, elapsed)
    except subprocess.TimeoutExpired as exc:
        elapsed = (time.monotonic() - t0) * 1000
        out = exc.stdout or ""
        err = exc.stderr or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        if isinstance(err, bytes):
            err = err.decode("utf-8", "replace")
        return PsqlResult(124, out, err + "\n[client timeout]", elapsed)


def explain_json(env, db: str, sql: str, prelude: list[str], *,
                 analyze: bool = True) -> tuple[dict, PsqlResult]:
    options = "ANALYZE, FORMAT JSON, VERBOSE, BUFFERS" if analyze else "FORMAT JSON, VERBOSE"
    stmt = f"EXPLAIN ({options}) {sql}"
    res = run_psql(env, db, list(prelude) + [stmt])
    if res.rc != 0:
        raise RuntimeError(res.err.strip() or f"psql rc={res.rc}")
    doc = json.loads(res.out)[0]
    return doc, res


def _strip_semicolon(sql: str) -> str:
    return sql.strip().rstrip(";").strip()


def _normalize_row(line: str) -> str:
    line = re.sub(r"(\d+)\.(\d*?)0+(\D|$)", r"\1.\2\3", line)
    return re.sub(r"\.(\D|$)", r"\1", line)


def result_digest(env, db: str, sql: str, prelude: list[str]) -> tuple[int, int, PsqlResult]:
    """逐行归一化数值尾零后求和哈希，避免不同设备的数值文本差异。"""
    res = run_psql(env, db, list(prelude) + [_strip_semicolon(sql)])
    if res.rc != 0:
        raise RuntimeError(res.err.strip() or f"psql rc={res.rc}")
    rows = [line for line in res.out.splitlines() if line.strip()]
    digest = sum(
        int(hashlib.sha1(_normalize_row(line).encode("utf-8")).hexdigest()[:12], 16)
        for line in rows
    )
    return len(rows), digest, res
