#!/bin/bash
# Complete the timed suffix after the per-command timeout. The graph jobs
# are single-threaded on separate sockets. The common wall timer begins
# at creation of the synthetic observations file.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=runs/exec_exp003_mvec_crossover_20261219/plot_data
epoch=$(stat -c %W "$out/synthetic_raw.csv")
deadline=$((epoch+1200))
test "$epoch" -gt 0
test ! -e "$out/stackoverflow_bonus.csv"
test ! -e "$out/continuation.txt"
start=$(date +%s)
timeout "$((deadline-start))" python3 src/continue_vector.py resume
finish=$(date +%s)
echo "stackoverflow,$((450+finish-start))" >>"$out/durations.csv"
timeout "$((deadline-finish))" bash -c 'until test -s wiki_job/duration.csv; do sleep 1; done'
cp wiki_job/wiki_{raw,bonus}.csv "$out/"
cat wiki_job/duration.csv >>"$out/durations.csv"
{
  echo "synthetic_start_epoch=$epoch"
  echo "stackoverflow_start_epoch=$((epoch+223))"
  echo "resume_start_epoch=$start"
  echo "resume_finish_epoch=$finish"
  echo "wiki_start_epoch=$(cat wiki_job/start)"
  echo "elapsed_seconds=$(($(date +%s)-epoch))"
  echo "Pinned single-thread replays. Wiki used CPU 48, other graphs and synthetic used CPU 12."
  lscpu -e=CPU,CORE,SOCKET,NODE | awk 'NR==1 || $1==12 || $1==48'
} > "$out/scheduling.txt"
cat "$out/durations.csv"
