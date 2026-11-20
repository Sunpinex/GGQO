#!/bin/bash
# 把数据库重启到 GPU3（当前唯一的空闲卡）。
export PGDATA=/home/xsy/GGQO/pgdata
export CUDA_VISIBLE_DEVICES=3
PGCTL=/home/xsy/.conda/envs/ggqo/bin/pg_ctl
LOG=/home/xsy/pg.log

$PGCTL -D "$PGDATA" stop -m fast -w -t 30 >/dev/null 2>&1
sleep 1
rm -f "$PGDATA/postmaster.pid" 2>/dev/null
rm -f "$PGDATA"/.pg_strom.*.gpuserv.sock 2>/dev/null

for i in 1 2 3; do
    $PGCTL -D "$PGDATA" -o "-p 5433" -l "$LOG" -w -t 60 start >/dev/null 2>&1
    sleep 4
    if /home/xsy/.conda/envs/ggqo/bin/pg_isready -q -h /tmp -p 5433; then
        echo "restart_db_gpu3: ok"
        exit 0
    fi
    sleep 3
done
echo "restart_db_gpu3: FAILED" >&2
exit 1
