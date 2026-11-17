#!/usr/bin/env bash
set -u
curl -sS -m 30 -L -o /tmp/pgstrom-v6.2.0.tar.gz \
  https://github.com/heterodb/pg-strom/archive/refs/tags/v6.2.0.tar.gz
ls -l /tmp/pgstrom-v6.2.0.tar.gz 2>/dev/null || echo download-failed
curl -sS -m 20 -o /dev/null -w "http=%{http_code}\n" \
  https://raw.githubusercontent.com/heterodb/pg-strom/v6.2.0/src/gpu_service.c || true
