#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cpu=${1:-12}
out=${2:-runs/rev1_lru_control_20261220}
mkdir -p "$out"
{
  date -u
  grep -m 1 'model name' /proc/cpuinfo
  taskset -c "$cpu" bash -c 'grep Cpus_allowed_list /proc/self/status'
  g++ --version | head -1
  echo 'g++ -O3 -march=native -std=c++20 src/lru_control.cpp'
  sha256sum src/{graph.hpp,bench.hpp,scalar_reference.hpp,lru_control.cpp,lru_control.sh} data/{wiki,super,askubuntu,stackoverflow}.bin
} > "$out/replay.txt"
g++ -O3 -march=native -std=c++20 src/lru_control.cpp -o "$out/lru_control"
taskset -c "$cpu" "$out/lru_control" "$out/lru_control.csv" "$cpu" 2>"$out/order.txt"
sha256sum "$out/lru_control.csv" | cut -d' ' -f1 >> "$out/replay.txt"
date -u >> "$out/replay.txt"
