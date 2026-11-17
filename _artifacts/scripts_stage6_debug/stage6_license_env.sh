#!/usr/bin/env bash
set -u
ls -l /home/xsy/GGQO/heterodb.license /home/xsy/GGQO/restart_db_licensed.sh 2>/dev/null
sed -n "1,40p" /home/xsy/GGQO/restart_db_licensed.sh 2>/dev/null
echo "== module env strings =="
strings /home/xsy/GGQO/heterodb-extra/usr/lib64/heterodb_extra.so.6.7 | grep -aiE "HETERODB_|license_file|LICENSE_PATH|/etc/" | head -10
