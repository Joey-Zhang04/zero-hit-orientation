#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p inputs
timeout 90 g++ -O3 -march=native -std=c++20 src/prepare.cpp -o prepare
for g in "$@"; do
 limit=0
 file=data/$g.gz
 case $g in
   askubuntu|mathoverflow) file=data/direct/$g.gz;;
   stackoverflow) file=data/staged/prefix.bin;;
 esac
 if [[ $g = stackoverflow ]]; then limit=10000000; fi
 timeout 90 sha256sum "$file" >inputs/$g.sha256
 timeout 180 gzip -dc "$file" | timeout 200 ./prepare "$g" data/$g.bin "$limit" >inputs/$g.row
 timeout 60 sha256sum data/$g.bin >>inputs/$g.sha256
 cat inputs/$g.row
done
