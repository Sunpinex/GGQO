#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/tpcds-kit || exit 1
mkdir -p /tmp/tpcds_queries
ok=0; fail=0
for i in $(seq 1 99); do
  tpl="query${i}.tpl"
  if [ ! -f "query_templates/$tpl" ]; then
    tpl=$(ls query_templates/query${i}_*.tpl 2>/dev/null | head -1 | xargs -r basename)
  fi
  if [ -z "$tpl" ] || [ ! -f "query_templates/$tpl" ]; then fail=$((fail+1)); continue; fi
  ./tools/dsqgen -DIRECTORY /home/xsy/GGQO/tpcds-kit/query_templates -TEMPLATE "$tpl" \
    -DIALECT netezza -SCALE 1 -FILTER Y > "/tmp/tpcds_queries/query${i}.sql" 2>/tmp/dsqgen_$i.log \
    && ok=$((ok+1)) || fail=$((fail+1))
done
echo "ok=$ok fail=$fail"
ls /tmp/tpcds_queries | wc -l
