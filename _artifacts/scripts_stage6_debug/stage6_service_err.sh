#!/usr/bin/env bash
set -u
grep -E "failed on|GPU Service|gpuserv" /home/xsy/pg.log | tail -15
