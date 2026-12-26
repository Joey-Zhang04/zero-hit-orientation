#!/usr/bin/env python3
"""Generate publication figures for the extended systems evaluation (Exp 1-6)."""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = Path(__file__).resolve().parent
WS = FIG_DIR.parents[1]
EXT = WS / "runs" / "exp_ext_20261226"

INK = "#222222"
BLUE = "#2B5B84"
TEAL = "#4E9A8E"
RED = "#B84A39"
GOLD = "#C99A2E"
SLATE = "#7A8491"
PURPLE = "#6C5B7B"

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Linux Libertine O", "STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "font.size": 6.8,
    "text.color": INK,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.55,
    "axes.axisbelow": True,
    "axes.labelsize": 7.0,
    "axes.labelcolor": INK,
    "axes.labelpad": 2.0,
    "axes.titlesize": 7.3,
    "axes.titlepad": 3.0,
    "legend.fontsize": 6.6,
    "legend.frameon": False,
    "legend.handlelength": 1.3,
    "legend.handletextpad": 0.4,
    "legend.columnspacing": 0.9,
    "grid.color": "#E2E2E2",
    "grid.linewidth": 0.4,
    "hatch.linewidth": 0.35,
    "figure.dpi": 300,
})
for ax_name in ("x", "y"):
    mpl.rcParams.update({
        f"{ax_name}tick.labelsize": 6.4,
        f"{ax_name}tick.direction": "in",
        f"{ax_name}tick.major.size": 2.2,
        f"{ax_name}tick.major.width": 0.5,
        f"{ax_name}tick.major.pad": 2.0,
    })


def load_csv(name: str) -> list[dict[str, str]]:
    with (EXT / name).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


GRAPHS = ["wiki", "super", "askubuntu", "stackoverflow"]
GLABELS = ["WT", "SU", "AU", "SO"]


def make_fig7_systems() -> None:
    """Four-panel systems figure:
    (a) p99.99 tail latency at D=512
    (b) Wide-vector replacement & capacity relative time at D=512
    (c) Hardware PMU LLC misses / update at D=512
    (d) Periodic-Prefix (update + reorient) vs HF-FIFO at D=512
    """
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.47))
    fig.subplots_adjust(left=0.055, right=0.992, bottom=0.21, top=0.80, wspace=0.34)

    # --- Panel (a): p99.99 wall-clock latency (us) at D=512 ---
    ax = axes[0]
    tail = {(r["graph"], r["method"]): float(r["p9999_ns"]) / 1e3
            for r in load_csv("tail_latency.csv") if int(r["D"]) == 512}
    x = np.arange(len(GRAPHS))
    w = 0.25
    bars_a = [
        ("prefix_freq_static", "Prefix", SLATE, ""),
        ("hf_fifo", "HF-FIFO", BLUE, ""),
        ("unbounded_flip", "Flip", RED, "///"),
    ]
    for i, (m, lab, col, hatch) in enumerate(bars_a):
        vals = [tail[g, m] for g in GRAPHS]
        ax.bar(x + (i - 1) * w, vals, width=w, color=col, hatch=hatch,
               edgecolor=INK, linewidth=0.45, label=lab, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(GLABELS)
    ax.set_ylabel(r"p99.99 ($\mu$s)")
    ax.set_title("(a) Tail latency ($D{=}512$)")
    ax.set_ylim(0, 245)
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="upper left", ncol=1, borderaxespad=0.2)

    # --- Panel (b): Wide-vector policy & capacity relative to HF-FIFO(2a) at D=512 ---
    ax = axes[1]
    pol = {(r["graph"], r["method"]): float(r["median_seconds"])
           for r in load_csv("vec_policy_cap.csv") if int(r["D"]) == 512}
    bars_b = [
        ("hf_fifo_half", r"$0.5\alpha$", GOLD, ""),
        ("hf_fifo_4a", r"$4\alpha$", TEAL, ""),
        ("hf_mark_ts", "Mark", PURPLE, "..."),
        ("hf_lru_ts", "LRU", RED, "///"),
    ]
    wb = 0.19
    for i, (m, lab, col, hatch) in enumerate(bars_b):
        vals = [pol[g, m] / pol[g, "hf_fifo"] for g in GRAPHS]
        ax.bar(x + (i - 1.5) * wb, vals, width=wb, color=col, hatch=hatch,
               edgecolor=INK, linewidth=0.45, label=lab, zorder=3)
    ax.axhline(1.0, color=INK, linestyle="--", linewidth=0.65, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(GLABELS)
    ax.set_ylabel(r"Time / FIFO$_{2\alpha}$ ($\times$)")
    ax.set_title("(b) Capacity & policy ($D{=}512$)")
    ax.set_ylim(0.85, 1.44)
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="upper center", ncol=2, borderaxespad=0.15, handlelength=1.0, columnspacing=0.6)

    # --- Panel (c): Hardware PMU LLC misses/update at D=512 ---
    ax = axes[2]
    pmu_raw = defaultdict(list)
    for r in load_csv("pmu_counters.csv"):
        if int(r["D"]) == 512:
            pmu_raw[r["graph"], r["method"]].append(float(r["llc_per_update"]))
    pmu = {k: median(v) for k, v in pmu_raw.items()}
    pgraphs = ["synthetic_burst", "askubuntu", "super", "wiki", "stackoverflow"]
    plabs = ["Syn", "AU", "SU", "WT", "SO"]
    xp = np.arange(len(pgraphs))
    wp = 0.26
    for i, (m, lab, col, hatch) in enumerate([
        ("ivme_static", "IVMe", SLATE, ""),
        ("prefix_freq_static", "Prefix", GOLD, "///"),
        ("hf_fifo", "HF-FIFO", BLUE, ""),
    ]):
        vals = [pmu[g, m] for g in pgraphs]
        ax.bar(xp + (i - 1) * wp, vals, width=wp, color=col, hatch=hatch,
               edgecolor=INK, linewidth=0.45, label=lab, zorder=3)
    ax.set_xticks(xp)
    ax.set_xticklabels(plabs)
    ax.set_ylabel("LLC misses / upd")
    ax.set_title("(c) PMU LLC misses ($D{=}512$)")
    ax.set_ylim(0, 565)
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="upper left", ncol=1, borderaxespad=0.2)

    # --- Panel (d): Periodic-Prefix vs HF-FIFO on WT & SO at D=512 ---
    ax = axes[3]
    pp = {(r["graph"], r["method"], int(r["window"])): (float(r["update_seconds"]), float(r["reorient_seconds"]))
          for r in load_csv("periodic_prefix.csv") if int(r["D"]) == 512}
    cats = [
        ("FIFO", "hf_fifo", 0),
        ("Pref", "prefix_freq_static", 0),
        ("1M", "periodic_prefix", 1000000),
        ("500K", "periodic_prefix", 500000),
        ("100K", "periodic_prefix", 100000),
    ]
    xc = np.arange(len(cats))
    wd = 0.34
    for gi, (g, glab, col_u, col_r) in enumerate([
        ("wiki", "WT", TEAL, "#A8D5CD"),
        ("stackoverflow", "SO", BLUE, "#9BB8D3"),
    ]):
        upds = [pp[g, m, W][0] / pp[g, "hf_fifo", 0][0] for _, m, W in cats]
        reos = [pp[g, m, W][1] / pp[g, "hf_fifo", 0][0] for _, m, W in cats]
        pos = xc + (gi - 0.5) * wd
        ax.bar(pos, upds, width=wd, color=col_u, edgecolor=INK, linewidth=0.45,
               label=f"{glab} upd", zorder=3)
        ax.bar(pos, reos, bottom=upds, width=wd, color=col_r, hatch="///",
               edgecolor=INK, linewidth=0.45, label=f"{glab} reo", zorder=3)
    ax.axhline(1.0, color=INK, linestyle="--", linewidth=0.65, zorder=4)
    ax.set_xticks(xc)
    ax.set_xticklabels([c[0] for c in cats], fontsize=6.0)
    ax.set_ylabel(r"Time / FIFO ($\times$)")
    ax.set_title("(d) Periodic-Prefix ($D{=}512$)")
    ax.set_ylim(0, 4.35)
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="upper left", ncol=2, borderaxespad=0.15, handlelength=0.9, columnspacing=0.45, fontsize=6.2)

    fig.savefig(FIG_DIR / "fig7_ext_systems.pdf")
    fig.savefig(FIG_DIR / "fig7_ext_systems.png", dpi=240)
    plt.close(fig)
    print("Saved fig7_ext_systems.pdf")


def make_fig8_regime() -> None:
    """Three-panel workload & regime figure:
    (a) Dynamic topology streams (D=64, insert-only & sliding-window)
    (b) Micro-batch coalescing speedup over Prefix (B=1..512, D=512)
    (c) Synthetic burst length x hot-set drift phase heatmap (D=512)
    """
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.47), gridspec_kw={"width_ratios": [1.22, 1.05, 1.15]})
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.22, top=0.80, wspace=0.30)

    # --- Panel (a): Dynamic topology streams (D=64) ---
    ax = axes[0]
    ds = {(r["graph"], r["regime"], r["method"]): float(r["total_seconds"])
          for r in load_csv("dynamic_stream.csv") if int(r["D"]) == 64}
    x = np.arange(len(GRAPHS))
    w = 0.20
    # Show speedup of dyn_hf_fifo over dyn_static_home and dyn_ivme for insert-only and sliding-window
    series = [
        ("insert_only", "dyn_static_home", "Ins: Home", BLUE, ""),
        ("insert_only", "dyn_ivme", "Ins: Deg.", TEAL, ""),
        ("sliding_window", "dyn_static_home", "Win: Home", GOLD, "///"),
        ("sliding_window", "dyn_ivme", "Win: Deg.", RED, "///"),
    ]
    for i, (reg, m, lab, col, hatch) in enumerate(series):
        vals = [ds[g, reg, m] / ds[g, reg, "dyn_hf_fifo"] for g in GRAPHS]
        ax.bar(x + (i - 1.5) * w, vals, width=w, color=col, hatch=hatch,
               edgecolor=INK, linewidth=0.45, label=lab, zorder=3)
    ax.axhline(1.0, color=INK, linestyle="--", linewidth=0.65, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(GLABELS)
    ax.set_ylabel(r"End-to-end speedup ($\times$)")
    ax.set_title("(a) Dynamic topology streams ($D{=}64$)")
    ax.set_ylim(0.85, 1.56)
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="upper left", ncol=2, borderaxespad=0.18, handlelength=0.95, columnspacing=0.55, fontsize=6.1)

    # --- Panel (b): Micro-batch coalescing (D=512) ---
    ax = axes[1]
    mb = {(r["graph"], int(r["batch_size"]), r["method"]): float(r["median_seconds"])
          for r in load_csv("microbatch.csv")}
    bs = [1, 8, 32, 128, 512]
    xb = np.arange(len(bs))
    styles = [
        ("wiki", "WT", BLUE, "o", "-"),
        ("stackoverflow", "SO", RED, "s", "-"),
        ("super", "SU", TEAL, "^", "--"),
        ("askubuntu", "AU", GOLD, "D", "--"),
    ]
    for g, lab, col, mk, ls in styles:
        ys = [mb[g, b, "prefix_freq_static"] / mb[g, b, "hf_fifo"] for b in bs]
        ax.plot(xb, ys, marker=mk, linestyle=ls, color=col, linewidth=1.15,
                markersize=3.6, label=lab, zorder=4)
    ax.axhline(1.0, color=INK, linestyle=":", linewidth=0.7, zorder=2)
    ax.set_xticks(xb)
    ax.set_xticklabels([str(b) for b in bs])
    ax.set_xlabel("Micro-batch size $B$")
    ax.set_ylabel(r"FIFO / Prefix ($\times$)")
    ax.set_title("(b) Micro-batching ($D{=}512$)")
    ax.set_ylim(0.66, 1.65)
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="lower left", ncol=2, borderaxespad=0.12, handlelength=1.0, columnspacing=0.48, fontsize=6.2)

    # --- Panel (c): Synthetic burst length x hot-set drift heatmap (D=512, HF-FIFO / Prefix) ---
    ax = axes[2]
    from matplotlib.colors import TwoSlopeNorm
    ph = {(float(r["drift_frac"]), int(r["burst_len"])): float(r["speedup_over_prefix"])
          for r in load_csv("phase_diagram.csv") if int(r["D"]) == 512}
    drifts = [0.0, 0.5, 1.0]
    bursts = [1, 2, 4, 8, 16, 32]
    mat = np.array([[ph[d, L] for L in bursts] for d in drifts])
    logm = np.log2(mat)
    norm = TwoSlopeNorm(vmin=-0.85, vcenter=0.0, vmax=1.85)
    ax.imshow(logm, cmap="RdBu", norm=norm, aspect="auto")
    for i in range(len(drifts)):
        for j in range(len(bursts)):
            val = mat[i, j]
            txt_col = "white" if (logm[i, j] > 0.95 or logm[i, j] < -0.50) else INK
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=6.3, fontweight="bold" if val >= 1.0 else "normal",
                    color=txt_col)
    ax.set_xticks(np.arange(len(bursts)))
    ax.set_xticklabels([str(L) for L in bursts])
    ax.set_yticks(np.arange(len(drifts)))
    ax.set_yticklabels(["0%", "50%", "100%"])
    ax.set_xlabel("Burst length $L$")
    ax.set_ylabel("Hot-set drift")
    ax.set_title(r"(c) Regime map: FIFO/Prefix ($D{=}512$)")

    fig.savefig(FIG_DIR / "fig8_ext_regime.pdf")
    fig.savefig(FIG_DIR / "fig8_ext_regime.png", dpi=240)
    plt.close(fig)
    print("Saved fig8_ext_regime.pdf")


if __name__ == "__main__":
    make_fig7_systems()
    make_fig8_regime()
