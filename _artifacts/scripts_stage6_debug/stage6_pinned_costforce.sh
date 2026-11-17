#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="SELECT count(*), max(b.pad) FROM lineitem l JOIN orders o ON l.l_orderkey=o.o_orderkey JOIN big_build b ON l.l_partkey=b.id"
$PSQL -p 5433 -d tpch -X \
  -c "SET pg_strom.force_device='gpu';" \
  -c "SET pg_strom.gpu_setup_cost=0;" \
  -c "SET pg_strom.gpu_tuple_cost=0;" \
  -c "SET pg_strom.gpu_operator_cost=0;" \
  -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
  -c "SET pg_strom.pinned_inner_buffer_partition_size='1024MB';" \
  -c "SET pg_strom.join_order='1,2,3';" \
  -c "EXPLAIN (ANALYZE, VERBOSE) $Q" 2>&1 | grep -E "GpuJoin|GpuScan|Hash Join|Execution Time|ERROR" | head -12
echo "== pinned log =="
grep "GGQO_PINNED" /home/xsy/pg.log | tail -3
/home/xsy/.conda/envs/ggqo/bin/pg_isready -h /tmp -p 5433
