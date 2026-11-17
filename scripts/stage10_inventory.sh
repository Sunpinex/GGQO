#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
echo "== databases =="
$PSQL -p 5433 -l -A -t | cut -d'|' -f1 | grep -v '^$' | head -20
echo "== home dirs =="
ls /home/xsy/GGQO | head -20
echo "== tpcds queries =="
ls /home/xsy/GGQO/tpcdsgen/queries 2>/dev/null | head -8
echo "== job dirs =="
ls -d /home/xsy/GGQO/*job* 2>/dev/null | head
