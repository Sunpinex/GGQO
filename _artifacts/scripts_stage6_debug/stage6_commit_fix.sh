#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-master || exit 1
printf '%s\n' "stage6: fix pinned inner buffer header copy and filter" > /tmp/commit_msg.txt
git add -A
git commit -q -F /tmp/commit_msg.txt
git log --oneline -1
