#!/usr/bin/env bash
set -u
MOD=/home/xsy/GGQO/heterodb-extra/usr/lib64/heterodb_extra.so.6.7
strings "$MOD" | grep -aiE "\.license|/etc/|LICENSE_PATH|HETERODB" | head -10
LD_LIBRARY_PATH=/home/xsy/GGQO/heterodb-extra/usr/lib64 ldd "$MOD" 2>&1 | head -8
