#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-master || exit 1
grep -n "extra_pathname\|extra_module\|HETERODB_EXTRA_PATHNAME" src/*.c src/*.h | head -10
echo "== module license strings =="
strings /home/xsy/GGQO/heterodb-extra/usr/lib64/heterodb_extra.so.6.7 | grep -iE "license|/etc/" | head -10
