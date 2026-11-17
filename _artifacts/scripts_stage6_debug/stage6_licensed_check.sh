#!/usr/bin/env bash
set -u
ls -l /home/xsy/heterodb.license /home/xsy/cufile_compat.so /home/xsy/license_shim.so 2>/dev/null
ls -d /home/xsy/heterodb-extra67 2>/dev/null && find /home/xsy/heterodb-extra67 -name "*.so*" | head -3
echo "== license head =="
head -12 /home/xsy/heterodb.license 2>/dev/null
