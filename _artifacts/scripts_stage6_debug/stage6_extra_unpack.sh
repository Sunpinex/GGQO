#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-master || exit 1
grep -n "dlopen\|extra.so\|LICENSE\|license" src/extra.c | head -15
echo "== strings =="
strings /home/xsy/.conda/envs/ggqo/lib/pg_strom.so | grep -i "heterodb" | head -10
echo "== download =="
curl -sS -m 60 -L -o /tmp/heterodb-extra.deb \
  https://heterodb.github.io/swdc/deb/heterodb-extra_6.7-1_amd64.deb
ls -l /tmp/heterodb-extra.deb
mkdir -p /home/xsy/GGQO/heterodb-extra
dpkg-deb -x /tmp/heterodb-extra.deb /home/xsy/GGQO/heterodb-extra
find /home/xsy/GGQO/heterodb-extra -name "*.so*" -o -name "*license*" | head -10
