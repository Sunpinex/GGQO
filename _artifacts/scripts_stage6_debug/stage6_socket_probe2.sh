#!/usr/bin/env bash
set -u
echo "== processes =="
ps -ef | grep -E "postgres|gpuserv" | grep -v grep | head -15
echo "== sockets anywhere =="
find /tmp /home/xsy/GGQO/pgdata -maxdepth 2 -name ".pg_strom*" 2>/dev/null | head -10
echo "== recent service log =="
grep -iE "gpuserv|GPU Service" /home/xsy/pg.log | tail -8
