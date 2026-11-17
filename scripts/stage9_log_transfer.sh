#!/usr/bin/env bash
set -u
LOG=/home/xsy/pg.log
echo "== dma/transfer lines =="
grep -iE "dma|transfer" "$LOG" | tail -8
echo "== counts =="
grep -icE "dma|transfer" "$LOG"
