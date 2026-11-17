#!/usr/bin/env bash
set -u
. /etc/os-release 2>/dev/null || true
echo "os=${PRETTY_NAME:-unknown}"
sudo -n true 2>/dev/null && echo "sudo=yes" || echo "sudo=no"
nvidia-smi -L 2>/dev/null | head -4
nvidia-smi --query-gpu=uuid,name --format=csv,noheader 2>/dev/null | head -4
curl -sS -m 20 -o /dev/null -w "deb_http=%{http_code}\n" \
  https://heterodb.github.io/swdc/deb/heterodb-extra_6.7-1_amd64.deb || true
