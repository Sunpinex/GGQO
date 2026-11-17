#!/usr/bin/env bash
# Pinned inner buffer reproduction for upstream PG-Strom.
# Usage: bash repro_pinned_upstream.sh [query.sql]
set -u
PORT="${PGPORT:-5433}"
DB="${PGDATABASE:-tpch}"
PSQL="${PSQL:-psql}"
QUERY_FILE="${1:-/home/xsy/GGQO/tpchgen/queries/tpch-10.sql}"
LOG_FILE="${PGLOG:-/home/xsy/pg.log}"

if [ ! -f "$QUERY_FILE" ]; then
  echo "query file not found: $QUERY_FILE" >&2
  exit 2
fi
QUERY="$(sed 's/;[[:space:]]*$//' "$QUERY_FILE")"

echo "== pinned 1MB =="
"$PSQL" -p "$PORT" -d "$DB" -X \
  -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
  -c "EXPLAIN (ANALYZE, VERBOSE) $QUERY" 2>&1 | \
  grep -E "ERROR|Execution Time" | head -3

echo "== device assertion =="
grep -i "assert" "$LOG_FILE" 2>/dev/null | tail -2
