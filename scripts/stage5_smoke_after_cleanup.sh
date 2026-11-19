#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/repo || exit 1
PYTHONPATH=src /home/xsy/.conda/envs/ggqo/bin/python -c "import ggqo.labels, ggqo.plan, ggqo.db, ggqo.runner; print('imports ok')"
/home/xsy/.conda/envs/ggqo/bin/pg_isready -h /tmp -p 5433
/home/xsy/.conda/envs/ggqo/bin/python scripts/stage5_validate.py 2>&1 | tail -3
