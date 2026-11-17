#!/usr/bin/env bash
set -u
echo "== current libcufile symbol =="
nm -D /usr/local/cuda/lib64/libcufile.so.0 2>/dev/null | grep -c "cuFileStreamRegister"
echo "== other libcufile =="
find /usr/local/cuda* /home/xsy/.conda/envs/ggqo -name "libcufile.so*" 2>/dev/null | head -5
echo "== older module versions =="
for v in 6.2 6.3 6.4 6.5 6.6; do
  code=$(curl -sS -m 15 -o /dev/null -w "%{http_code}" \
    "https://heterodb.github.io/swdc/deb/heterodb-extra_${v}-1_amd64.deb" || true)
  echo "$v -> $code"
done
