#!/usr/bin/env bash
set -u
echo "== nvcc =="
( /usr/local/cuda/bin/nvcc --version 2>&1 | tail -2 ) || echo no-nvcc
echo "== pynvml =="
/home/xsy/.conda/envs/ggqo/bin/python -c "import pynvml; print('pynvml ok')" 2>&1 | tail -2
echo "== compute apps =="
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>&1 | head -5
echo "== pinned small build =="
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X \
  -c "SET pg_strom.pinned_inner_buffer_threshold = '1MB';" \
  -c "EXPLAIN (ANALYZE, VERBOSE) SELECT count(*) FROM lineitem l JOIN part p ON l.l_partkey = p.p_partkey;" 2>&1 | grep -E "Pinned|buffer usage|Execution Time|ERROR" | head -8
echo "== ready =="
/home/xsy/.conda/envs/ggqo/bin/pg_isready -h /tmp -p 5433
