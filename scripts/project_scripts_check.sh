#!/usr/bin/env bash
set -u
ls /home/xsy/GGQO/repo/scripts | grep -E "stage6_(make|mp_|pin_|calib|threshold)" | head -20
echo "count=$(ls /home/xsy/GGQO/repo/scripts | wc -l)"
