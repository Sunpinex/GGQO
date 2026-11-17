#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X <<'SQL'
CREATE TABLE IF NOT EXISTS orders_ph (LIKE orders INCLUDING ALL)
  PARTITION BY HASH (o_orderkey);
CREATE TABLE IF NOT EXISTS orders_ph_0 PARTITION OF orders_ph FOR VALUES WITH (MODULUS 4, REMAINDER 0);
CREATE TABLE IF NOT EXISTS orders_ph_1 PARTITION OF orders_ph FOR VALUES WITH (MODULUS 4, REMAINDER 1);
CREATE TABLE IF NOT EXISTS orders_ph_2 PARTITION OF orders_ph FOR VALUES WITH (MODULUS 4, REMAINDER 2);
CREATE TABLE IF NOT EXISTS orders_ph_3 PARTITION OF orders_ph FOR VALUES WITH (MODULUS 4, REMAINDER 3);
CREATE TABLE IF NOT EXISTS lineitem_ph (LIKE lineitem INCLUDING ALL)
  PARTITION BY HASH (l_orderkey);
CREATE TABLE IF NOT EXISTS lineitem_ph_0 PARTITION OF lineitem_ph FOR VALUES WITH (MODULUS 4, REMAINDER 0);
CREATE TABLE IF NOT EXISTS lineitem_ph_1 PARTITION OF lineitem_ph FOR VALUES WITH (MODULUS 4, REMAINDER 1);
CREATE TABLE IF NOT EXISTS lineitem_ph_2 PARTITION OF lineitem_ph FOR VALUES WITH (MODULUS 4, REMAINDER 2);
CREATE TABLE IF NOT EXISTS lineitem_ph_3 PARTITION OF lineitem_ph FOR VALUES WITH (MODULUS 4, REMAINDER 3);
INSERT INTO orders_ph SELECT * FROM orders;
INSERT INTO lineitem_ph SELECT * FROM lineitem;
ANALYZE orders_ph;
ANALYZE lineitem_ph;
SQL
Q="SELECT count(*) FROM lineitem_ph l JOIN orders_ph o ON l.l_orderkey = o.o_orderkey;"
for flag in on off; do
  echo "== partitionwise join $flag =="
  $PSQL -p 5433 -d tpch -X -c "SET pg_strom.enable_partitionwise_gpujoin = '$flag';" \
    -c "EXPLAIN (ANALYZE, VERBOSE) $Q" | grep -E "Append|GpuJoin|GpuScan|Execution Time" | head -20
done
