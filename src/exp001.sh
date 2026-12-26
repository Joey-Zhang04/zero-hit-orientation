#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=runs/exec_exp001_invariants_20261219/plot_data
mkdir -p "$out"
start=$(date +%s)
timeout 75 g++ -std=c++20 -O3 -march=native -Wall -Wextra src/exp001_verify.cpp -o exp001
timeout 105 ./exp001 "$out"
timeout 110 python3 src/exact.py "$out"
echo "verification,$(($(date +%s)-start))" > "$out/durations.csv"
