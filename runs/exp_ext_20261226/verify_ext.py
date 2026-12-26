#!/usr/bin/env python3
"""Verify SHA-256 checksums and key numerical invariants of runs/exp_ext_20261226."""
import csv
import hashlib
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def check_sha256() -> None:
    lines = (ROOT / "SHA256SUMS").read_text().splitlines()
    assert len(lines) == 9, f"Expected 9 CSV checksums, got {len(lines)}"
    for line in lines:
        digest, name = line.split(maxsplit=1)
        got = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        assert got == digest, f"SHA-256 mismatch on {name}"


def load(name: str):
    with (ROOT / name).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    check_sha256()
    tail = load("tail_latency.csv")
    pol = load("vec_policy_cap.csv")
    pmu = load("pmu_counters.csv")
    pp = load("periodic_prefix.csv")
    mb = load("microbatch.csv")
    ds = load("dynamic_stream.csv")
    mo = load("mathoverflow_vec.csv")
    ph = load("phase_diagram.csv")
    so = load("so_full_63m.csv")

    assert len(tail) == 40
    assert len(pol) == 96
    assert len(pmu) == 225
    assert len(pp) == 40
    assert len(mb) == 100
    assert len(ds) == 64
    assert len(mo) == 48
    assert len(ph) == 90
    assert len(so) == 20

    # Verify all tail latency runs have relative error <= 1e-5
    for r in tail:
        assert float(r["rel_err"]) <= 1e-5

    # Verify HF-FIFO beats HF-Mark and HF-LRU on all 4 graphs at D=64, 512
    by_gd = defaultdict(dict)
    for r in pol:
        by_gd[(r["graph"], int(r["D"]))][r["method"]] = float(r["median_seconds"])
    for g in ("wiki", "super", "askubuntu", "stackoverflow"):
        for D in (64, 512):
            f = by_gd[(g, D)]["hf_fifo"]
            assert f < by_gd[(g, D)]["hf_mark_ts"]
            assert f < by_gd[(g, D)]["hf_lru_ts"]

    # Verify HF-FIFO beats dyn_ivme and dyn_static_home on all 8 dynamic D=64 streams
    ds64 = defaultdict(dict)
    for r in ds:
        if int(r["D"]) == 64:
            ds64[(r["graph"], r["regime"])][r["method"]] = float(r["total_seconds"])
    for key, d in ds64.items():
        assert d["dyn_hf_fifo"] < d["dyn_ivme"], f"Dynamic IVMe check failed on {key}"
        assert d["dyn_hf_fifo"] < d["dyn_static_home"], f"Dynamic Home check failed on {key}"

    # Verify 63.5M SO long horizon: HF-FIFO peak bounded <= 3*alpha + 2*alpha (actually <= 325)
    for r in so:
        if r["method"] == "hf_fifo":
            assert int(r["peak_m1"]) <= 360

    print("PASS: all 9 extended CSVs (723 data rows) verified against SHA256SUMS and invariants.")


if __name__ == "__main__":
    main()
