# Zero-Hit-Access Online Graph Orientation for Locality-Aware Incremental Join-Aggregate Maintenance

English | [简体中文](README_zh-CN.md)

**Authors:** Zuowei Zhang (`zuowei.zhang@mail.ustc.edu.cn`), Yule Zhang (`acabao666@gmail.com`), Lingjie Kong (`konglingjie@mail.ustc.edu.cn`)  
**Affiliation:** University of Science and Technology of China, Hefei, China  
**Repository:** https://github.com/Joey-Zhang04/zero-hit-orientation

Public artifact and manuscript repository for our PVLDB Vol. 20 (VLDB 2027) submission.

## Overview

In incremental maintenance of bilinear join-aggregates, a hub update requires only a single partial-sum read when all incident edges point inward. Shifting temporal bursts erode static orientations, while inspecting incoming edges on a hit forfeits that fast path.

This work introduces **zero-hit-access online graph orientation** (`HF-FIFO`, `HF-Mark`, and `HF-LRU`): each edge carries a fixed home direction (out-degree at most *α*) and each vertex maintains a bounded reversal cache of capacity *K*.

### Key Results
- **Worst-Case Bound:** Every update touches at most 2*α* + *K* edges; against an offline orientation of out-degree at most *d*, `HF-FIFO` achieves a tight competitive factor of 2(*K* + 1) / (*K* + 1 − *d*) in fused edge cost for *K* ≥ *d* ≥ *α*.
- **Hit-Memory Separation:** On inward stars at live cap *d*, hit-oblivious randomized policies face a *d*/4 lower bound, whereas a single timestamp per vertex enables `HF-Mark` to attain a 4*H*<sub>*d*</sub> upper bound.
- **Temporal Locality & AVX-512F Throughput:** Across four SNAP temporal graphs (Wiki-Talk, Super User, Ask Ubuntu, and Stack Overflow), `HF-FIFO` cuts edge touches by 1.79–2.81× over the best non-oracle static plan. With AVX-512F vector payloads, it outperforms both Static Degeneracy and IVMe starting at width *D* ∈ {16, 64} and outperforms Prefix at *D* ∈ {64, 128}, reaching 1.07–1.54× speedup over Prefix (1.20–1.79× over topology baselines) at *D* = 512, while cutting peak scalar touches by 5.96–20.50× relative to Unbounded Flip.

## Repository Layout

- [Paper (`release/main.pdf`)](release/main.pdf): Main manuscript (12 body pages + 2 pages of references, 50 bibliography entries, built with official PVLDB `acmart.cls` v2.19).
- [Technical Report (`release/tech_report.pdf`)](release/tech_report.pdf): Companion report with complete record-level proofs, edge-lifetime accounting, and extended systems evaluation tables (18 pages).
- [Reproduction Guide (`release/reproduction.md`)](release/reproduction.md): End-to-end build, benchmark replay, and verification instructions.
- [Limitations (`release/limitations.md`)](release/limitations.md): Scope, comparator dependence, and known limitations.
- `src/`: C++20 implementations (`HF-FIFO`, `HF-Mark`, `HF-LRU`, Static Degeneracy, IVMe, Degree, Prefix, Periodic-Prefix, Unbounded Flip, intrusive dynamic topology engine, PMU profiling, and micro-batch/phase benchmarks) and Python analysis/verification scripts.
- `runs/`: Archived experimental measurements (invariants, locality, AVX-512F crossovers, scalar LRU controls, and `exp_ext_20261226` extended systems benchmarks) with SHA-256 checksum manifests.
- `manuscript/`: LaTeX sources, official PVLDB 2027 template files (`acmart.cls` v2.19, `pvldb.sty`, `ACM-Reference-Format.bst`), and figure/table generation scripts.

## Quick Verification

Verify archived checksums, medians, and extended benchmark invariants directly from the repository root:

```bash
python3 manuscript/qa/check_replays.py
python3 runs/rev1_lru_control_20261220/verify.py
python3 runs/exp_ext_20261226/verify_ext.py
```

The two TeX entry points in `release/` match those in `manuscript/`. Build them inside `manuscript/` to use the shared sections, figures, tables, bibliography, and bundled PVLDB 2027 template files.
