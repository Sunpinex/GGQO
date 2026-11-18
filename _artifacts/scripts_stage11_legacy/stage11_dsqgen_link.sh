#!/usr/bin/env bash
set -eu
cd /home/xsy/GGQO/tpcds-kit/tools
CF="-D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE -DYYDEBUG -DLINUX -g -Wall -fcommon"
gcc $CF -c y.tab.c -o y.tab.o
gcc $CF -c QgenMain.c -o QgenMain.o
gcc -o dsqgen address.o date.o decimal.o dist.o error_msg.o expr.o eval.o genrand.o \
  grammar_support.o keywords.o list.o nulls.o permute.o print.o QgenMain.o \
  query_handler.o r_params.o scaling.o StringBuffer.o substitution.o tdefs.o \
  text.o tokenizer.o w_inventory.o y.tab.o release.o scd.o build_support.o parallel.o -lm
ls -l dsqgen
