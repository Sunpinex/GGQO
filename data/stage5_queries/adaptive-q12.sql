-- Q12 放置实验。用 psql 传入 window（interval）和 threshold（行数）。
-- 用临时表保留过滤结果，取得真实行数后再选择后缀哈希连接设备。
\set ON_ERROR_STOP on

BEGIN ISOLATION LEVEL REPEATABLE READ;
SET LOCAL statement_timeout='30s';
SET LOCAL jit=off;
SET LOCAL max_parallel_workers_per_gather=0;
SET LOCAL enable_nestloop=off;
SET LOCAL enable_mergejoin=off;
SET LOCAL pg_strom.enabled=off;
SET LOCAL pg_strom.cpu_fallback=off;
SET LOCAL pg_strom.enable_select_into_direct=off;
SET LOCAL pg_strom.pinned_inner_buffer_threshold=0;

\echo GGQO_PREFIX
EXPLAIN (ANALYZE, VERBOSE, BUFFERS, FORMAT JSON)
CREATE TEMP TABLE ggqo_q12_filtered ON COMMIT DROP AS
SELECT l_orderkey, l_shipmode FROM public.lineitem WHERE l_shipmode in ('AIR', 'REG AIR')
   and l_commitdate < l_receiptdate
   and l_shipdate < l_commitdate
   and l_receiptdate >= '1993-01-01'::date
   and l_receiptdate <  '1993-01-01'::date + :'window'::interval;
SELECT count(*) AS observed_rows, count(*) >= :'threshold'::bigint AS use_gpu
FROM pg_temp.ggqo_q12_filtered
\gset
ANALYZE pg_temp.ggqo_q12_filtered;

\if :use_gpu
  SET LOCAL pg_strom.enabled=on;
  SET LOCAL pg_strom.device_map='scan:orders=cpu;scan:f=cpu;join:orders+f=gpu;preagg:f,orders=cpu';
  \echo GGQO_DECISION gpu :observed_rows
\else
  \echo GGQO_DECISION cpu :observed_rows
\endif

\echo GGQO_SUFFIX
EXPLAIN (ANALYZE, VERBOSE, BUFFERS, FORMAT JSON)
CREATE TEMP TABLE ggqo_q12_result ON COMMIT DROP AS
SELECT l_shipmode,
       sum(case when o_orderpriority = '1-URGENT'
                  or o_orderpriority = '2-HIGH'
                then 1
                else 0
            end) as high_line_count,
       sum(case when o_orderpriority <> '1-URGENT'
                 and o_orderpriority <> '2-HIGH'
                then 1
                else 0
            end) as low_line_count
FROM public.orders, pg_temp.ggqo_q12_filtered AS f
WHERE o_orderkey = l_orderkey
 group by l_shipmode
 order by l_shipmode;

SET LOCAL pg_strom.device_map='';
SET LOCAL pg_strom.enabled=off;
\echo GGQO_RESULT
SELECT * FROM pg_temp.ggqo_q12_result ORDER BY l_shipmode;
COMMIT;
