#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-master || exit 1
ls -l src/Makefile src/Makefile.cuda 2>&1 | head -3
grep -n "install" src/Makefile | head -5
head -20 src/Makefile
