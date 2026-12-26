# Timestamp replacement control

The four scalar chronological streams use the prepared graph binaries. From the repository root on Linux with those files under `data/`, run

```sh
bash src/lru_control.sh 12
python3 runs/rev1_lru_control_20261220/verify.py
```

An optional second argument to the shell script selects another output directory if the original archive should be preserved. Run verification against the archived path. The recorded date, compiler, CPU affinity, hashes of inputs and source, and SHA-256 digest of the compact CSV are in `replay.txt`. The runner prints each permutation of six policy and capacity combinations to `order.txt` in execution order. A fresh generator seeded with 147081 shuffles the order once per round for each graph. Marking uses a separate generator with seed 147081, reset on each replay.

The instrumented pass checks every query output against an independent fixed orientation and reports the sum, mean and maximum of per-update M1 work. This work counts home traversals, flush traversals and evictions. The additional inspection counter counts resident timestamps examined during victim selection. FIFO directly dequeues the head, with zero timestamp inspections. HF-Mark counts every resident in its first pass. When an unmarked resident exists it also counts the second pass through the selected rank inclusive. HF-LRU scans the full queue once and keeps the first minimum. Removing the selected item shifts preceding entries to preserve FIFO tie order. These queue moves and other metadata operations contribute to elapsed time but do not count as timestamp inspections. HF-Mark and HF-LRU both write the same per-vertex last-update scalar on every update, even pure hits. Only HF-Mark needs an epoch array.

Each of the five bulk timing passes uses the uninstrumented kernel and starts from a fresh layout and zero payloads. Elapsed seconds exclude layout and payload allocation, include queue maintenance and selection, and are summarized by the median. Each pass checks final query parity and CPU affinity. The verification script checks source and output digests, all permutations, recorded timing medians, scan-count identities and touch parity for both original policies against archived chronological streams.
