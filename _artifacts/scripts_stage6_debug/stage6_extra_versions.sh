#!/usr/bin/env bash
set -u
curl -sS -m 30 https://heterodb.github.io/swdc/deb/ | grep -oE "heterodb-extra_[0-9.]+-1_amd64.deb" | sort -u | head -20
