"""从冻结划分和基准 SQL 文件建立阶段 5 的静态覆盖清单。"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import sqlglot
from sqlglot import exp


_QUERY_NAMES = {
    "tpch": "tpch-{:02d}.sql",
    "tpcds": "query{:d}.sql",
    "job": "job-{:03d}.sql",
}

# TPC-H 与 TPC-DS 的基准列名前缀用于解析未限定的连接列。
_COLUMN_PREFIXES = {
    "tpch": {
        "customer": "c_", "lineitem": "l_", "nation": "n_", "orders": "o_",
        "part": "p_", "partsupp": "ps_", "region": "r_", "supplier": "s_",
    },
    "tpcds": {
        "call_center": "cc_", "catalog_page": "cp_", "catalog_returns": "cr_",
        "catalog_sales": "cs_", "customer": "c_", "customer_address": "ca_",
        "customer_demographics": "cd_", "date_dim": "d_",
        "household_demographics": "hd_", "income_band": "ib_", "inventory": "inv_",
        "item": "i_", "promotion": "p_", "reason": "r_", "ship_mode": "sm_",
        "store": "s_", "store_returns": "sr_", "store_sales": "ss_", "time_dim": "t_",
        "warehouse": "w_", "web_page": "wp_", "web_returns": "wr_",
        "web_sales": "ws_", "web_site": "web_",
    },
}

_TARGET_SCOPE_NODES = (
    exp.With, exp.Subquery, exp.Exists, exp.Window, exp.SetOperation, exp.Lateral,
)


def query_file(repo_root: Path, bench: str, query_id: str) -> Path:
    """返回唯一基准主文件路径。TPC-DS Q12 使用 query12.sql。"""
    if bench not in _QUERY_NAMES or not re.fullmatch(r"[0-9]+", str(query_id)):
        raise ValueError(f"无效的基准查询编号 {bench} {query_id}")
    name = _QUERY_NAMES[bench].format(int(query_id))
    return repo_root / "data" / f"{bench}_queries" / name


def _parse_benchmark(data: bytes) -> tuple[exp.Expression | None, str]:
    try:
        statements = [
            node for node in sqlglot.parse(
                data.decode("utf-8"), read="postgres", error_level=sqlglot.ErrorLevel.RAISE
            )
            if node is not None and not isinstance(node, exp.Semicolon)
        ]
    except (UnicodeError, sqlglot.errors.SqlglotError):
        return None, "parse_error"
    if len(statements) != 1:
        return None, "requires_one_statement"
    root = statements[0]
    if not isinstance(root, (exp.Select, exp.SetOperation)):
        return None, "requires_select"
    if root.find(exp.DDL, exp.DML, exp.Into, exp.Lock, exp.Command):
        return None, "write_or_lock"
    if root.find(exp.Anonymous):
        return None, "unrecognized_function"
    return root, "single_read_only_query"


def _conjuncts(condition: exp.Expression):
    condition = condition.unnest()
    if isinstance(condition, exp.And):
        yield from _conjuncts(condition.this)
        yield from _conjuncts(condition.expression)
    else:
        yield condition


def _connected_by_equality(
    bench: str, bindings: dict[str, str], conditions: list[exp.Expression],
) -> bool:
    def column_alias(column: exp.Expression) -> str | None:
        if not isinstance(column, exp.Column):
            return None
        if column.table:
            alias = column.table.lower()
            return alias if alias in bindings else None
        prefixes = _COLUMN_PREFIXES.get(bench, {})
        matches = [
            alias for alias, relation in bindings.items()
            if relation in prefixes and column.name.lower().startswith(prefixes[relation])
        ]
        return matches[0] if len(matches) == 1 else None

    neighbors: dict[str, set[str]] = {alias: set() for alias in bindings}
    for condition in conditions:
        for part in _conjuncts(condition):
            if isinstance(part, exp.EQ):
                left, right = column_alias(part.this), column_alias(part.expression)
                if left and right and left != right:
                    neighbors[left].add(right)
                    neighbors[right].add(left)

    pending = [next(iter(bindings))]
    seen = set()
    while pending:
        alias = pending.pop()
        if alias not in seen:
            seen.add(alias)
            pending.extend(neighbors[alias] - seen)
    return len(seen) == len(bindings)


def _target_shape(
    bench: str, root: exp.Expression,
) -> tuple[list[str], list[str], str | None]:
    if not isinstance(root, exp.Select) or root.find(*_TARGET_SCOPE_NODES):
        return [], [], "unsupported_query_scope"
    from_ = root.args.get("from_")
    if from_ is None:
        return [], [], "requires_base_table"
    joins = root.args.get("joins") or []
    tables = [from_.this, *(join.this for join in joins)]
    if any(not isinstance(table, exp.Table) or not isinstance(table.this, exp.Identifier)
           for table in tables):
        return [], [], "requires_flat_base_tables"

    aliases = []
    relations = []
    for table in tables:
        ref = table.args.get("alias")
        alias = ref.this if ref else table.this
        if not isinstance(alias, exp.Identifier) or alias.args.get("quoted"):
            return [], [], "unsupported_table_alias"
        name = alias.name.lower()
        if not re.fullmatch(r"[a-z_][a-z0-9_]*", name) or name in aliases:
            return [], [], "ambiguous_table_alias"
        aliases.append(name)
        relations.append(table.name.lower())

    if any(
        join.side or join.kind not in {"", "INNER", "CROSS"} or join.method
        or join.args.get("using")
        for join in joins
    ):
        return aliases, relations, "requires_inner_joins"
    where = root.args.get("where")
    conditions = [where.this] if where is not None else []
    conditions.extend(join.args["on"] for join in joins if join.args.get("on") is not None)
    if not _connected_by_equality(bench, dict(zip(aliases, relations)), conditions):
        return aliases, relations, "missing_connected_equi_joins"
    return aliases, relations, None


def inventory(repo_root: Path, splits: dict) -> dict:
    """清点所有划分。设备指派资格由静态形状给出，实际计划留待运行核对。"""
    entries = []
    for bench, assignments in splits["splits"].items():
        for query_id in sorted(assignments, key=int):
            path = query_file(repo_root, bench, query_id)
            try:
                data = path.read_bytes()
            except FileNotFoundError:
                data = None
            root, reason = _parse_benchmark(data) if data is not None else (None, "missing_sql_file")
            aliases, relations, target_reason = (
                _target_shape(bench, root) if root is not None else ([], [], reason)
            )
            entries.append({
                "bench": bench,
                "query_id": query_id,
                "split": assignments[query_id],
                "sql_file": path.relative_to(repo_root).as_posix(),
                "sql_sha256": hashlib.sha256(data).hexdigest() if data is not None else None,
                "read_only": root is not None,
                "read_only_reason": reason,
                "target_eligible": target_reason is None,
                "target_reason": target_reason,
                "aliases": aliases,
                "relations": relations,
            })
    return {
        "schema": "ggqo.stage5.static-coverage.v1",
        "split_sha256": splits["sha256"],
        "parser_version": sqlglot.__version__,
        "entries": entries,
    }
