#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=runs/exec_exp003_mvec_crossover_20261219/plot_data
mkdir -p "$out"
if [[ "${1:-}" == build ]]; then
 timeout 100 g++ -std=c++20 -O3 -march=native -fopenmp-simd src/exp003.cpp -o exp003
 grep -m1 '^flags' /proc/cpuinfo > "$out/cpu_flags.txt"
 timeout 60 python3 src/isa.py "$out"
 timeout 60 python3 src/audit_isa.py "$out"
 shift
fi
for g in "$@"; do
 if [[ $g != synthetic ]]; then sha256sum -c "$out/model.sha256"; fi
 start=$(date +%s)
 timeout 450 ./exp003 "$g" "$out"
 if [[ $g == synthetic ]]; then
    timeout 45 python3 src/calibrate.py "$out"
    sha256sum "$out/model.json" > "$out/model.sha256"
 fi
 echo "$g,$(($(date +%s)-start))" >> "$out/durations.csv"
 tail -1 "$out/durations.csv"
done
