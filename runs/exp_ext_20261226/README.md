# Extended Systems Evaluation Archive (`exp_ext_20261226`)

All measurements in this directory were collected strictly serially on a single pinned core (`taskset -c 12`) of an Intel Xeon Platinum 8336C host (2.30 GHz, AVX-512F, 54 MiB L3 per socket) with `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `OPENBLAS_NUM_THREADS=1`.

## Files

- `tail_latency.csv`: Per-update wall-clock latency quantiles (`p50`, `p95`, `p99`, `p99.9`, `p99.99`, `max`, counts above 10 us and 100 us) and paired bulk runtimes at `D=64, 512` across the four primary graphs.
- `vec_policy_cap.csv`: Five-repeat randomized AVX-512F timings (`D=64, 512`), build times, and layout/payload memory footprints across static baselines, `Unbounded Flip`, `HF-FIFO` (`K = 0.5a, a, 2a, 4a`), `HF-Mark` (`a, 2a`), and `HF-LRU` (`a, 2a`).
- `pmu_counters.csv`: Three-repeat user-space Linux `perf_event_open` hardware PMU counters (`cycles`, `instructions`, `IPC`, `LLC cache misses`, `branch misses`) at `D=1, 64, 512` across the four primary graphs and the synthetic burst calibration workload.
- `periodic_prefix.csv`: Five-repeat comparison against `Periodic-Prefix` re-oriented every `W in {100K, 500K, 1M}` updates (`D=64, 512`), separating update time from full partial-sum recomputation time.
- `microbatch.csv`: Five-repeat micro-batch coalesced updates (`B in {1, 8, 32, 128, 512}`) at `D=512`.
- `dynamic_stream.csv`: Three-repeat intrusive dynamic-topology streams (`D=1, 64`) with real unseen edge insertions (`insert_only`) and sliding-window edge deletions (`sliding_window`), separating topology maintenance time from value-update time.
- `mathoverflow_vec.csv`: Five-repeat AVX-512F width grid (`D=1..512`) on supplemental `MathOverflow`.
- `phase_diagram.csv`: Controlled synthetic burst length (`L in {1, 2, 4, 8, 16, 32}`) by hot-set drift (`0%, 50%, 100%`) sweep across `D=1..512`.
- `so_full_63m.csv`: Full 63,497,050-event Stack Overflow chronological horizon (`41,984,101` mapped updates across five 10M-update epochs) comparing touch rates and peak work stability.
- `SHA256SUMS`: SHA-256 digest manifest for all nine CSV files.

## Verification

Run from the repository root:

```bash
python3 runs/exp_ext_20261226/verify_ext.py
```
