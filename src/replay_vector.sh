#!/bin/bash
# Reproduce in a clean working directory. The original run resumed a
# partial Stack Overflow command. This replay gives that job the full
# remaining wall interval, with identical methods, order and seeds.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=runs/exec_exp003_mvec_crossover_20261219/plot_data
test ! -f "$out/durations.csv"
timeout 150 taskset -c 12 bash src/exp003.sh build
epoch=$(date +%s)
timeout 440 taskset -c 12 bash src/exp003.sh synthetic askubuntu super
sha256sum -c "$out/model.sha256"
start=$(date +%s)
(
 sleep 151
 first=$(date +%s)
 timeout "$((epoch+1200-first))" taskset -c 48 ./exp003 wiki "$out"
 echo "wiki,$(($(date +%s)-first))" >>"$out/durations.csv"
) &
wiki_pid=$!
timeout "$((epoch+1200-start))" taskset -c 12 ./exp003 stackoverflow "$out"
echo "stackoverflow,$(($(date +%s)-start))" >>"$out/durations.csv"
wait "$wiki_pid"
echo "elapsed_seconds=$(($(date +%s)-epoch))" >"$out/scheduling.txt"
