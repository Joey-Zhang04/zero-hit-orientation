#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=runs/exec_exp002_locality_20261219/plot_data
mkdir -p "$out"
if [[ "${1:-}" == build ]]; then
 timeout 90 g++ -O3 -march=native -std=c++20 src/exp002.cpp -o exp002
 shift
fi
for g in "$@"; do
 start=$(date +%s)
 timeout 500 ./exp002 "$g" "$out"
 echo "$g,$(($(date +%s)-start))" >> "$out/durations.csv"
 tail -1 "$out/durations.csv"
done
