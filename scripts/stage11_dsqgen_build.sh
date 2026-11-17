#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/tpcds-kit/tools || exit 1
make -B dsqgen CFLAGS="-D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE -DYYDEBUG -DLINUX -g -Wall -fcommon" > /tmp/dsqgen_build.log 2>&1
tail -5 /tmp/dsqgen_build.log
ls -l dsqgen 2>/dev/null || exit 1
