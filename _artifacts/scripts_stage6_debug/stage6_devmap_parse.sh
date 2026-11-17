#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-master || exit 1
sed -n "505,560p" src/main.c
echo "== startup gpu =="
grep -iE "device attrs|gpu.*detected|numGpuDevAttrs|GPU[0-9]" /home/xsy/pg.log | tail -8
