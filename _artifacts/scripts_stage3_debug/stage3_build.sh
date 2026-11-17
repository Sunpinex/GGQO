#!/usr/bin/env bash
set -eu
cd /home/xsy/GGQO/pg-strom-master
git add -A
git commit -q -m "stage3: force GPU by penalizing CPU competing paths"
echo "COMMIT: $(git log -1 --format=%H)"
source /home/xsy/GGQO/env.sh
echo "== make =="
make -j32 2>&1 | tail -30
echo "== install =="
make install 2>&1 | tail -5
