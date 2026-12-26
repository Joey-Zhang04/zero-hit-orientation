# Replaying the graph orientation experiments

Run from a fresh directory on the Linux benchmark host with these sources under `src/`. Use Linux x86-64, AVX-512F, g++ 12, Python 3.11, NumPy, SciPy, binutils and GNU coreutils. All measurement loops are serial. Thread limits are set by the shell scripts. Stage the same gzip archives as `data/wiki.gz`, `data/super.gz`, `data/direct/askubuntu.gz` and `data/direct/mathoverflow.gz`. Source URLs are `https://snap.stanford.edu/data/<source>.txt.gz` using the source column of graphs.csv.

The regular Stack Overflow transfer timed out after 180 seconds. Independent HTTP ranges recovered the complete file for preprocessing. Use `python3 src/fetch.py stackoverflow` then `python3 src/prefix.py` beside that archive and copy the resulting prefix.bin to data/staged/prefix.bin. Hash the raw content as well as the gzip container because gzip versions can vary. The 10M selected events come from a stable sort of the full file. The supplemental MathOverflow graph is evaluated only in scalar locality tests, outside the four primary benchmarks.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout 600 taskset -c 12 bash src/prepare.sh wiki super askubuntu stackoverflow mathoverflow
timeout 300 taskset -c 14 bash -c 'bash src/exp001.sh && bash src/dynamic.sh'
timeout 1200 taskset -c 12 bash src/exp002.sh build wiki super askubuntu stackoverflow mathoverflow
timeout 1350 bash src/replay_vector.sh
bash src/lru_control.sh 12
timeout 120 taskset -c 12 bash src/package.sh 1 2 3
```

### Scalar replacement comparison

The control script builds the timestamp comparison and runs the four primary graphs on the specified core. It expects the prepared graph binaries in the working directory. An optional second argument selects the output directory. Use a fresh directory to preserve the archived times. The separate comparison records five bulk times per policy and capacity, plus the inspection count, mean and peak from a counted pass. The verification program beside the archived CSV compares the two common policies with the original chronological measurements and checks scan identities, timing order and hashes.

The compiled vector dispatcher now also instantiates the timestamp-LRU code. The disassembly check includes all six compiled policy specializations at each width. The seven vector methods, their timing order and the synthetic calibration design are unchanged. HF-LRU measurements are scalar only.

### Invariants

One record per live edge is owned by the engine. Handles are invalidated by erase. Each allocation gets a strictly increasing lifetime number. Vertex headers and live records are charged by sizeof, excluding allocator overhead, the observer and the external reference. Every policy record load passes through Engine::load. A read means one logical record snapshot. Link stores use handles and zero-outdegree steps never load a record. Auditing counters are separate observer state. Full-state validation visits every record outside the update interval. On a flip the old head loses the old tail contribution and the old tail receives the old head contribution. With all outgoing edges flipped, the resulting incoming sum is the complete neighborhood used for the Q increment. Evictions only restore a home edge. A switch normalizes to the new home and never inserts into a reverse queue.

Each update or structural operation is checked using direct int64 summation. The additional dynamic DP charges one per insertion/deletion, permits either inserted direction, and charges existing orientation changes on all surviving edges. Home recourse is charged separately to the algorithm and comparator bound. Static backward DP enumerates every feasible initial state and every atomic successor. The arbitrary-start cost includes the disagreement charge. Edge weights in the signed stress tests are independent of the cost coefficients.

### Star certificates

For cyclic visits to n = K+1 leaves for L rounds, every initially uncached leaf costs at least one during that round, including any pre-flip. Initially all n are uncached. Keeping d fixed leaves after their first visit attains OPT = L(n-d)+d. FIFO misses every time and pays 2Ln-K. cyclic.csv compares the finite fractions, limiting coefficients and small DP cross-checks.

For the oblivious trace, start with an ordered list of d leaves. In each new phase prepend the previously cold leaf and drop the last leaf. Repeat that list d+65 times, using paired +1 and −1 updates. No request depends on an algorithm draw. With 32 transitions, OPT is exactly d+64. An offline strategy fills the initial set and exchanges one pair at each phase change. An optimum must reach the full active set in every phase, since every complete cycle without that state costs at least one and d+65 exceeds this strategy's entire cost. The required state changes cost at least d+64. Post-start ratios divide by 64 and full ratios include the initial d on both sides.

FIFO ejects the next requested leaf until it reaches the cold leaf. For random eviction the unique missing leaf moves on each fault to a uniformly chosen resident. The cold leaf is absorbing, with probability 1/d on each fault. rational.json stores exact one-phase values conditional on entering with the previous set. Mark-TS samples an unmarked resident. With j candidates the cold victim ends the chain and other ranks leave one through j−1 candidates, giving E(j)=1+sum(E(0),…,E(j−1))/j=H_j. The Monte Carlo trials carry their actual states across phases. These finite experiments test three policies. They cannot certify a universal lower bound for every randomized policy.

### Temporal graphs and timing

Separate source and destination IDs, preserve event order for ties, deduplicate prefix edges and count prefix endpoint occurrences before deduplication. Each held-out pair updates source then destination, including isolated vertices. All temporal weights and scalar increments are one. IVMe uses heavy/light orientation with threshold ceil(sqrt(m)). Equal keys keep the exact peeling direction. Oracle frequencies are recomputed on the evaluated sequence. The primary FIFO and Mark-TS names denote twice alpha. The suffixes _a and _4a identify other capacities.

Original and shuffled Q traces are compared pointwise with an independent degree/id cache and the final value is checked by direct summation. Raw touch tables use M1 = traversals + evictions. Quantiles are nearest ranks. Latency files use nanoseconds and include per-update clock overhead. The timing files use separate uninstrumented whole-trace passes with five shuffled method orders, reset state, no forced cache flush and no build time in the update interval. Layout bytes exclude the graph and payload. IQR uses the second and fourth sorted observations. No guarantee of exclusive hardware or fixed clock frequency is assumed.

### M-vec

Graph replays run on pinned, separate sockets for Wiki-Talk (CPU 48) and Stack Overflow (CPU 12). The 1,200-second elapsed budget starts with synthetic calibration and includes the overlap. Summed job time is reported independently. Stack Overflow reached the original 450-second command timeout. continue_vector.py retained every flushed timing, replayed the method-order shuffles and timed only missing rows. The continuation checks the FP arithmetic opcode sequence against the original executable and the row order against the complete Ask Ubuntu run. See scheduling.txt and continuation.txt. The clean replay uses a longer per-command allowance within the same overall wall limit.

Each width uses the same first min(2M, available) held-out vertex updates. Aligned float32 vectors use deterministic integer-valued increments from −1 to 1, with a double accumulator for Q. The final Q of every repetition is checked against independently accumulated double vectors and a direct double edge sum. Relative error divides by max(1,abs(reference)). This checks the specified workload, with no assertion about general floating-point drift.

On the separate synthetic graph, 180,000 vertices and 360,000 distinct edges follow truncated power-law endpoint sampling with exponent 0.82. Three request distributions and five configurations vary traversal, flush and eviction counts. Fit nonnegative least squares with equal weight on squared relative errors of the 15 medians at each width. The model in nanoseconds is setup × updates + prop × traversals + flip × changes. Traversals include flushes. Dynamic changes equal traversals plus evictions. Static changes are zero. The model hash is checked before each real run. Predictions condition on recorded operation counts. MAPE weights the 72 graph, width and method medians equally. Crossing requires a strict win over both static comparators at the same width. A pair of absent crossings passes with distance zero.

isa.csv counts register and FMA occurrences by instruction in each timed execute symbol. isa_compute.csv restricts to arithmetic, and kernel_samples.txt provides disassembly examples. Instruction counts are static, including loop bodies only once. The bonus compares one unit-weight scalar aggregate with four simultaneous signed, endpoint-weighted scalar aggregates. A separate direct recomputation checks all four. This changes memory traffic as well as arithmetic and cannot establish a universal speedup ceiling.
