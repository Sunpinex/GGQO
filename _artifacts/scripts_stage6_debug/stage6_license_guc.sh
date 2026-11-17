#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-master || exit 1
grep -rn "license" src/main.c src/misc.c src/executor.c 2>/dev/null | grep -iv "licensee" | head -15
echo "== sql =="
grep -rn "license" sql/*.sql 2>/dev/null | head -10
