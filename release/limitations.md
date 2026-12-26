# Scope and limitations

## What the bounds cover

Each term in the bilinear query has two possible owners. General multiway joins may involve more keys. The randomized lower bound concerns orientation-based maintenance with a strict pure-hit interface. A standalone star can instead keep one global weighted leaf sum and update it in time linear in payload width. At equal live capacity on inward stars, HF-Mark attains a competitive factor of 4 H_d. General graphs allow up to α + d outgoing edges for this policy.

## Throughput depends on the comparator

The crossovers below give the first strictly positive throughput advantage for HF-FIFO on the tested width grid of 1, 16, 64, 128, 256 and 512. The Topology column uses the faster of the two tested vector topology baselines, Static Degeneracy and IVMe. The scalar locality comparison also includes Degree. Prefix uses endpoint frequencies from the training events and remains static throughout replay. It beats both Static Degeneracy and IVMe in all 24 cells.

| Graph | Topology crossover | Prefix crossover | Predicted (Prefix) | At 512 over topology | At 512 over Prefix |
|---|---:|---:|---:|---:|---:|
| Wiki-Talk | 16 | 64 | 64 | 1.787× | 1.541× |
| Super User | 64 | 128 | >512 | 1.204× | 1.082× |
| Ask Ubuntu | 64 | 64 | >512 | 1.198× | 1.074× |
| Stack Overflow | 64 | 64 | 256 | 1.668× | 1.446× |

At width 16 on Wiki-Talk, HF-FIFO delivers 0.931× Prefix throughput and loses all five repeats. At width 1, it loses to static adjacency on every graph. In the four-sum scalar ablation, only Wiki-Talk (1.22×) and Ask Ubuntu (1.02×) beat Static Degeneracy. Super User and Stack Overflow reach 0.96× and 0.88×. The ablation changes both the number of sums and the cost of computing weights.

The model places all four crossovers against the faster of Static Degeneracy and IVMe within one grid step. Against Prefix it does so only on Wiki-Talk. A prediction above 512 means no win on the grid. Pooled mean absolute percentage error rises from 16.12% for 72 medians to 16.73% for 96 including Prefix. Hardware PMU counters at D=512 (Section 9.4) trace Stack Overflow's 36.51% underestimation to severe LLC pressure (418--509 static LLC misses/update and IPC 0.80--0.82 on its 2.68 GiB payload, compared with 23 misses/update and IPC 1.84 on the 703 MiB synthetic calibration burst). Changes in hardware, locality or kernel implementation can affect these results.

## Peak work, tail latency, and victim selection

Unbounded Flip achieves 1.032×–1.135× HF-FIFO bulk throughput across the 24 payload cells, while its maximum single-update work on full scalar traces is 5.96×–20.50× that of HF-FIFO (2.83× on supplemental MathOverflow, from 425 to 150 touches). Measured per-update wall-clock latency at D=512 confirms a three-way trade-off: HF-FIFO cuts p99.99 latency by 1.63×–2.40× relative to Unbounded Flip (66.8, 38.7, 25.8, and 113.3 μs compared with 109.0, 93.0, 51.7, and 212.6 μs) and reduces spikes above 100 μs (7/1/1/1,130 from 255/122/8/3,114), whereas static Prefix retains the lowest p99.99 on all four graphs (31.5, 11.9, 9.9, and 39.3 μs) due to strict out-degree bounds.

In the full-suite scalar benchmark, HF-Mark saves 2.60%–3.81% of HF-FIFO touches at capacity α and takes 1.93×–3.31× the time; at 2α it saves 1.39%–2.49% and takes 1.77×–2.91× the time. In the dedicated three-policy comparison, HF-LRU saves more touches than HF-Mark in all eight cases, and HF-FIFO is fastest in all eight (HF-LRU takes 1.85×–3.15× at α and 1.65×–2.58× at 2α). At D=512, wider vector propagation narrows the gap to 1.026×–1.091× for HF-LRU (2α) and 1.042×–1.118× for HF-Mark (2α), yet HF-FIFO remains fastest among bounded replacement rules on every primary graph at both D=64 and D=512.

## Micro-batching and dynamic topology

Under micro-batch coalescing at D=512 (B=1 to 512), coalescing removes 30%–49% of updates at B=512: HF-FIFO retains a 1.15× speedup over Prefix (1.29×–1.32× over IVMe) on Wiki-Talk and Stack Overflow, whereas heavy coalescing (B ≥ 128) absorbs short bursts on Super User and Ask Ubuntu and shifts the lead back to Prefix (0.88×–0.95×). On dynamic topology streams with unseen edge insertions and sliding-window deletions (D=64), intrusive HF-FIFO outperforms dynamic Home (1.12×–1.36×) and greedy dynamic Degree (1.03×–1.35×) end to end, though topology edits add lookup and home-maintenance overhead outside the fixed-graph model.
