#!/usr/bin/env python3
"""Extract the chronological update stream for all 63.5M Stack Overflow events
projected onto the 10M-prefix vertex ID space (exact match with prepare.cpp)."""
import gzip
import struct
import sys
from pathlib import Path
import numpy as np


def main() -> None:
    gz_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    with gzip.open(gz_path, "rb") as f:
        rows = np.fromstring(f.read(), dtype=np.int32, sep=" ").reshape(-1, 3)
    assert len(rows) == 63497050, f"Unexpected row count {len(rows)}"
    order = np.argsort(rows[:, 2], kind="stable")
    rows = rows[order]

    cut_prefix = 10000000
    pref = rows[:cut_prefix]
    # Exact role-separated vertex ID space matching prepare.cpp
    ids = np.unique(np.concatenate([2 * pref[:, 0], 2 * pref[:, 1] + 1]))
    n_verts = len(ids)
    assert n_verts == 703198, f"Expected 703198 vertices, got {n_verts}"

    # Map all post-5M-cut events (from event 5,000,000 through 63,497,050)
    # onto the prefix vertex ID space (keeping updates to vertices in the graph)
    tail = rows[5000000:]
    u_raw = 2 * tail[:, 0]
    v_raw = 2 * tail[:, 1] + 1
    both = np.empty(len(tail) * 2, dtype=np.int32)
    both[0::2] = u_raw
    both[1::2] = v_raw

    idx = np.searchsorted(ids, both)
    valid = (idx < n_verts) & (ids[np.minimum(idx, n_verts - 1)] == both)
    mapped = idx[valid].astype("<i4")

    with out_path.open("wb") as out:
        out.write(struct.pack("<Q", len(mapped)))
        out.write(mapped.tobytes())
    print(
        f"Prepared SO full horizon: raw_tail_updates={len(both)}, "
        f"mapped_updates={len(mapped)} ({100.0*len(mapped)/len(both):.2f}%), "
        f"path={out_path}"
    )


if __name__ == "__main__":
    main()
