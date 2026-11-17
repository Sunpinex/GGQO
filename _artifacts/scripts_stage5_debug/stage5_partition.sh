#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X <<'SQL'
CREATE TABLE IF NOT EXISTS orders_p_v1 (LIKE orders INCLUDING ALL)
  PARTITION BY RANGE (o_orderdate);
CREATE TABLE IF NOT EXISTS orders_p_v1_1992 PARTITION OF orders_p_v1
  FOR VALUES FROM (MINVALUE) TO ('1993-01-01');
CREATE TABLE IF NOT EXISTS orders_p_v1_1993 PARTITION OF orders_p_v1
  FOR VALUES FROM ('1993-01-01') TO ('1994-01-01');
CREATE TABLE IF NOT EXISTS orders_p_v1_1994 PARTITION OF orders_p_v1
  FOR VALUES FROM ('1994-01-01') TO ('1995-01-01');
CREATE TABLE IF NOT EXISTS orders_p_v1_1995 PARTITION OF orders_p_v1
  FOR VALUES FROM ('1995-01-01') TO ('1996-01-01');
CREATE TABLE IF NOT EXISTS orders_p_v1_1996 PARTITION OF orders_p_v1
  FOR VALUES FROM ('1996-01-01') TO ('1997-01-01');
CREATE TABLE IF NOT EXISTS orders_p_v1_1997 PARTITION OF orders_p_v1
  FOR VALUES FROM ('1997-01-01') TO ('1998-01-01');
CREATE TABLE IF NOT EXISTS orders_p_v1_1998 PARTITION OF orders_p_v1
  FOR VALUES FROM ('1998-01-01') TO (MAXVALUE);
INSERT INTO orders_p_v1 SELECT * FROM orders;
ANALYZE orders_p_v1;
SQL
Q="SELECT count(*) FROM lineitem l JOIN orders_p_v1 o ON l.l_orderkey = o.o_orderkey WHERE o.o_orderdate < DATE '1994-01-01';"
echo "== partitionwise on =="
$PSQL -p 5433 -d tpch -X -c "SET pg_strom.enable_partitionwise_gpujoin = on;" \
  -c "EXPLAIN (ANALYZE, VERBOSE) $Q" | grep -E "Append|GpuJoin|GpuScan|Execution Time|Partition" | head -20
echo "== partitionwise off =="
$PSQL -p 5433 -d tpch -X -c "SET pg_strom.enable_partitionwise_gpujoin = off;" \
  -c "EXPLAIN (ANALYZE, VERBOSE) $Q" | grep -E "Append|GpuJoin|GpuScan|Execution Time|Partition" | head -20
