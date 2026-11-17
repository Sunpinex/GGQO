#!/usr/bin/env bash
set -u
curl -sS -m 30 https://api.github.com/repos/heterodb/pg-strom/tags | grep -m 10 '"name"'
echo "== releases =="
curl -sS -m 30 https://api.github.com/repos/heterodb/pg-strom/releases | grep -m 10 '"tag_name"'
