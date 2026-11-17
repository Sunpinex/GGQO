#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-master || exit 1
echo "== tags =="
git tag | tail -10
echo "== head =="
git log --oneline -5
echo "== first =="
git log --oneline --reverse | head -3
