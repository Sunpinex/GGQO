#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-master || exit 1
grep -n "KDS_GET_HASHSLOT" src/xpu_common.h | head -3
grep -n "KDS_HEAD_LENGTH" src/xpu_common.h | head -3
grep -n "KDS_GET_ROWINDEX" src/xpu_common.h | head -3
sed -n '1440,1478p' src/xpu_common.h
