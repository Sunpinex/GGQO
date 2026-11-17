#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-master || exit 1
printf '%s\n' "stage7: model_costs GUC for scan and join pricing" > /tmp/pg_commit_msg.txt
git add -A
git commit -q -F /tmp/pg_commit_msg.txt
git log --oneline -1
git status --short | head -3
