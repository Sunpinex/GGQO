#!/usr/bin/env bash
set -u
echo "== sockets =="
ls -l /tmp/.pg_strom* 2>/dev/null | head -5
echo "== service logs =="
grep -iE "gpuserv|gpu service|gpu-server" /home/xsy/pg.log | tail -12
echo "== source =="
cd /home/xsy/GGQO/pg-strom-master || exit 1
grep -rn "gpuserv_ready_accept" src/*.c src/*.h | head -5
