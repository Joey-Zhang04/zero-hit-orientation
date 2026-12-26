#!/bin/bash
set -euo pipefail
out=runs/exec_exp001_invariants_20261219/plot_data
start=$(date +%s)
timeout 40 g++ -O3 -std=c++20 -march=native -Wall -Wextra src/dynamic_dp.cpp -o dynamic_dp
timeout 40 ./dynamic_dp "$out"
echo "dynamic_dp,$(($(date +%s)-start))" >> "$out/durations.csv"
