#!/bin/bash
# Run from the experiment root on the Linux benchmark host after successful replay.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for id in "$@"; do
 case "$id" in
   1) folder=runs/exec_exp001_invariants_20261219; bins="exp001 dynamic_dp";;
   2) folder=runs/exec_exp002_locality_20261219; bins="exp002";;
   3) folder=runs/exec_exp003_mvec_crossover_20261219; bins="exp003";;
   *) exit 2;;
 esac
 timeout 30 python3 src/summarize.py "$id"
 mkdir -p "$folder/src"
 cp src/* "$folder/src/"
 {
   uname -msr
   grep -m1 '^model name' /proc/cpuinfo
   g++ --version | sed -n '1p'
   python3 -V
   timeout 15 python3 -c 'import numpy,scipy;print(numpy.__version__,scipy.__version__)'
   echo "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1"
   sha256sum $bins
 } >"$folder/environment.txt"
 (cd "$folder" && find metrics.json environment.txt plot_data src -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS && sha256sum --quiet -c SHA256SUMS)
done
