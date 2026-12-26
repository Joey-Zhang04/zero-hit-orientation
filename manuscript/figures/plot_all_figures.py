#!/usr/bin/env python3
"""Generate the graph-update plots at their final two-column print size.

All plotted measurements come from archived runs.
Axis positions below use PDF points (72 per inch), independent of PNG DPI.
"""
from __future__ import annotations

import csv
import sys
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from matplotlib.markers import MarkerStyle
from matplotlib.text import Text
from matplotlib.transforms import Bbox

FIG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FIG_DIR.parent))
from runtime_data import MODEL_METHODS, PREFIX, TOPOLOGY, Runtime

RUNS = FIG_DIR.parents[1] / "runs"
R1 = RUNS / "exec_exp001_invariants_20261219" / "plot_data"
R2 = RUNS / "exec_exp002_locality_20261219" / "plot_data"
R3 = RUNS / "exec_exp003_mvec_crossover_20261219" / "plot_data"
GRAPHS = {"wiki": "Wiki-Talk", "super": "Super User",
          "askubuntu": "Ask Ubuntu", "stackoverflow": "Stack Overflow"}

# Reference thresholds shown in plots (baseline touches / HF-FIFO touches).
LOCALITY_TARGET = 1.5
SPIKE_TARGET = 5.0
MAPE_TARGET_PCT = 15.0

INK, BLUE, RED, GRAY, GREEN = (
    "#1A1A1A", "#2B5C8F", "#B83A2D", "#6E7781", "#2B7A5B")
BAR_EDGE = dict(edgecolor=INK, linewidth=.45)
STYLE = {
    "font.family": "serif",
    "font.serif": ["Linux Libertine O", "STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 7,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "axes.linewidth": .6, "axes.axisbelow": True, "axes.labelsize": 7.8,
    "axes.labelpad": 2.0, "axes.titlesize": 8, "axes.titlepad": 4,
    "grid.color": "#D8DDE4", "grid.linewidth": .4, "grid.alpha": .9,
    "grid.linestyle": "--", "lines.linewidth": 1, "lines.markersize": 3.6,
    "lines.markeredgewidth": .7, "hatch.linewidth": .33,
    "legend.frameon": False, "legend.fontsize": 7, "legend.handlelength": 2,
    "legend.borderaxespad": 0, "legend.borderpad": 0, "legend.handletextpad": .5,
    "legend.columnspacing": 1.6,
    **{f"axes.spines.{side}": True for side in ("left", "right", "top", "bottom")},
    **{f"{axis}tick.{prop}": value for axis in "xy" for prop, value in
       {"direction": "in", "major.size": 2.5, "major.width": .55,
        "major.pad": 2.4, "labelsize": 7, "color": INK}.items()},
}


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def canvas(height=1.68):
    return plt.figure(figsize=(7, height), dpi=300)


def panel(fig, left, right, title, bottom=28, grid="y", sharey=None):
    height = fig.get_figheight() * 72
    ax = fig.add_axes([left/504, bottom/height, (right-left)/504,
                       (height-30-bottom)/height], sharey=sharey)
    ax.set_title(title)
    # Reserve the full STIX ascender and descender heights in the PDF.
    ax.xaxis.labelpad = 4.8
    ax.grid(True, axis=grid, zorder=0)
    return ax


def legend(fig, *artists, **kwargs):
    fig.legend(handles=artists, labels=[h.get_label() for h in artists],
               ncol=len(artists), loc="upper center",
               bbox_to_anchor=(.5, 1-.055/fig.get_figheight()), **kwargs)


def check_markers(ax, renderer, name):
    """Detect clipped data symbols, including the stroke around each glyph."""
    points = renderer.points_to_pixels(1)
    glyphs = []
    for line in ax.lines:
        if line.get_transform() != ax.transData or line.get_marker() in (None, "", "None", "none"):
            continue
        style = MarkerStyle(line.get_marker())
        path = style.get_path().transformed(style.get_transform())
        bounds = path.get_extents()
        scale = points*line.get_markersize()
        stroke = points*line.get_markeredgewidth()/2
        for x, y in line.get_path().transformed(ax.transData).vertices:
            rect = Bbox.from_extents(x+scale*bounds.x0, y+scale*bounds.y0,
                                    x+scale*bounds.x1, y+scale*bounds.y1).padded(stroke)
            assert ax.bbox.contains(rect.x0, rect.y0) and ax.bbox.contains(rect.x1, rect.y1), name
            assert all(not rect.overlaps(t.get_window_extent(renderer)) for t in ax.texts), name
            glyphs.append(rect)
    # In policy panels the symbols in each row encode distinct measurements.
    # Other plots may intentionally show coincident series, e.g. equal times.
    if name == "fig5_capacity_policy":
        assert not any(x.overlaps(y) for x, y in combinations(glyphs, 2)), ax.get_title()


def export(fig, name):
    """Check visible text at print size, including the legend and tick labels."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = [(t.get_text(), t.get_window_extent(renderer))
              for t in fig.findobj(Text) if t.get_visible() and t.get_text()]
    overlaps = [(a, b) for (a, x), (b, y) in combinations(labels, 2)
                if x.overlaps(y)]
    if overlaps:
        raise ValueError(f"{name}: overlapping labels {overlaps[:4]}")
    for ax in fig.axes:
        check_markers(ax, renderer, name)
        if name == "fig3_mvec_crossover":
            badge, = [t for t in ax.texts if t.get_text().startswith("MAPE ")]
            b = badge.get_window_extent(renderer).transformed(ax.transAxes.inverted())
            assert .5 < b.x0 < b.x1 < 1 and 0 < b.y0 < b.y1 < .5, (name, b.bounds)
        for bar in ax.patches:
            top = bar.get_y() + bar.get_height()
            assert min(ax.get_ylim()) <= top <= max(ax.get_ylim()), (name, top)
        for line in ax.lines:
            if line.get_transform() != ax.transData:
                continue
            y = line.get_xydata()[:, 1]
            assert min(ax.get_ylim()) <= y.min() <= y.max() <= max(ax.get_ylim()), name
            for note in ax.texts:
                box = note.get_window_extent(renderer).padded(4)
                assert not line.get_path().transformed(ax.transData).intersects_bbox(
                    box, filled=False), (name, note.get_text(), line.get_label())
    # Preserve the shared 7-inch frame while allowing at least 0.03 in for ink.
    content = fig.get_tightbbox(renderer)
    trim = Bbox.union([content, fig.bbox_inches.padded(-.03)]).padded(.03)
    if max(trim.width-7, trim.height-fig.get_figheight()) > .01:
        raise ValueError(f"{name}: insufficient outer padding {content.bounds}")
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=300, bbox_inches=trim)
    print(f"{name}: {len(labels)} labels, 0 overlaps, 0 clipped markers")
    plt.close(fig)


def fig1_dichotomy_and_tightness():
    adv = read_csv(R1 / "adversary_summary.csv")
    ds = sorted({int(r["d"]) for r in adv})
    rows = {(r["policy"], int(r["d"])): r for r in adv}

    def values(policy, field="post_start_m1_ratio"):
        return [float(rows[policy, d][field]) for d in ds]

    fig = canvas()
    a = panel(fig, 27, 243, r"(a) Rotating star ($K=d$)", grid="both")
    fifo, = a.plot(ds, values("fifo"), color=RED, ls="--", marker="s",
                   markersize=5, markerfacecolor="white", label="HF-FIFO")
    err = dict(capsize=2, elinewidth=.7, capthick=.65)
    rand = a.errorbar(ds, values("random"), yerr=values("random", "post_start_sd"),
                      color=GRAY, ls="-.", marker="^", label="HF-Rand", **err)
    mark = a.errorbar(ds, values("mark_ts"), yerr=values("mark_ts", "post_start_sd"),
                      color=BLUE, marker="o", markersize=4.6, markerfacecolor="white",
                      label="HF-Mark", **err)
    harmonic, = a.plot(ds, values("mark_ts", "harmonic"), color=INK, ls=":",
                       marker="x", markersize=3, label=r"$H_d$", zorder=4)
    a.set(xticks=ds, xlabel=r"Capacity $d$", ylabel=r"Post-start $\mathrm{M1}/\mathrm{OPT}_d$",
          ylim=(0, 20), yticks=np.arange(0, 21, 5))

    d = 4  # Fixed comparator capacity for the augmentation sweep.
    cyclic = sorted((r for r in read_csv(R1 / "cyclic.csv") if int(r["d"]) == d),
                    key=lambda row: int(row["k"]))
    k = np.array([int(r["k"]) for r in cyclic])
    finite = [float(Fraction(r["finite_ratio"])) for r in cyclic]
    limit = [float(Fraction(r["limit"])) for r in cyclic]
    # The analytical formulas also define a continuous guide between sampled K.
    assert np.allclose(limit, 2*(k+1)/(k+1-d))
    curve_k = np.linspace(k.min(), k.max(), 200)
    low = (curve_k+1)/(curve_k+1-d)
    b = panel(fig, 282, 499, rf"(b) Cyclic star ($d={d}$)", grid="both")
    upper, = b.plot(curve_k/d, 2*low, color=BLUE, label="Upper bound")
    measured, = b.plot(k/d, finite, color=RED, ls="none", marker="D",
                       markerfacecolor="white", label="Finite replay")
    lower, = b.plot(curve_k/d, low, color=GRAY, ls="--", label="Deterministic lower bound")
    b.set(xlabel=r"Augmentation $K/d$", ylabel="M1 competitive ratio",
          xticks=k/d, ylim=(0, max(limit)*1.10), yticks=np.arange(0, 11, 2))
    legend(fig, fifo, rand, mark, harmonic, upper, measured, lower)
    export(fig, "fig1_dichotomy_tightness")


def fig2_locality_and_tails():
    rates = {r["graph"]: r for r in read_csv(R2 / "locality_gates.csv")}
    summary = {(r["graph"], r["method"]): r for r in read_csv(R2 / "locality_summary.csv")}
    for g in GRAPHS:
        row = rates[g]
        locality = min(float(row["weakest_static"]), float(row["shuffle_gap"]))
        spike = int(summary[g, "unbounded_flip"]["max"]) / int(summary[g, "hf_fifo"]["max"])
        assert (locality >= LOCALITY_TARGET) == (row["joint_pass"] == "True")
        assert (spike >= SPIKE_TARGET) == (row["spike_pass"] == "True")
    x = np.arange(len(GRAPHS))
    fig = canvas()
    a = panel(fig, 26, 242, "(a) Edge-touch reduction", bottom=16)
    comparisons = [
        ("static_degen", "Degeneracy", BLUE, ""),
        ("ivme_static", "IVMe", "#B6C7D8", "///"),
        ("static_degree", "Degree", GRAY, "..."),
        ("prefix_freq_static", "Prefix frequency", "#ACCEC0", "xxx"),
        ("shuffle_gap", "Shuffle", "#DFCAB4", "\\\\"),
        ("oracle_freq", "Oracle", "white", "++"),
    ]
    bars = []
    w = .85 / len(comparisons)
    for i, (key, label, color, hatch) in enumerate(comparisons):
        ratios = [float(rates[g][key]) for g in GRAPHS]
        bars.append(a.bar(x+(i-(len(comparisons)-1)/2)*w, ratios, w*.96, label=label,
                          color=color, hatch=hatch, **BAR_EDGE))
    target = a.axhline(LOCALITY_TARGET, color=RED, ls="--", lw=.9,
                       label=f"{LOCALITY_TARGET:g}× reference")
    a.set(ylabel="M1 ratio (baseline / HF-FIFO)", ylim=(0, 4), yticks=range(5))

    b = panel(fig, 286, 500, "(b) Single-update tails", bottom=16)
    tails = [("unbounded_flip", "max", "Flip max", "#DDABA5", "///"),
             ("hf_fifo", "max", "FIFO max", BLUE, ""),
             ("hf_fifo", "p99", "FIFO p99", "#ACCEC0", "...")]
    for i, (method, field, label, color, hatch) in enumerate(tails):
        values = [float(summary[g, method][field]) for g in GRAPHS]
        bars.append(b.bar(x+(i-1)*.26, values, .245, label=label, color=color,
                          hatch=hatch, **BAR_EDGE))
    b.set(yscale="log", ylim=(10, 10000), ylabel="M1 touches per update")
    log_ticks(b.yaxis)
    for ax in (a, b):
        ax.set_xticks(x, GRAPHS.values())
        ax.set_xlim(-.49, len(GRAPHS)-.48)
    legend(fig, *bars[:len(comparisons)], target, *bars[len(comparisons):],
           columnspacing=.95, handlelength=1.45)
    export(fig, "fig2_locality_tails")


def log_ticks(axis):
    low, high = np.log10(axis.get_view_interval())
    ticks = 10.0 ** np.arange(np.ceil(low), np.floor(high) + 1)
    axis.set_major_locator(ticker.FixedLocator(ticks))
    axis.set_major_formatter(ticker.LogFormatterMathtext(base=10))
    axis.set_minor_locator(ticker.NullLocator())


def fig3_mvec_crossover():
    rt = Runtime(GRAPHS)
    dims = rt.dims
    x = np.arange(len(dims))
    fig = canvas(1.56)
    first = None
    for i, (g, label) in enumerate(GRAPHS.items()):
        left = 27 + 120*i
        ax = panel(fig, left, left+111, f"({chr(97+i)}) {label}", bottom=25, sharey=first)
        if first is None:
            first = ax
            ax.set_ylabel("HF-FIFO / baseline")
        else:
            ax.tick_params(labelleft=False)

        actual = rt.crossing(g, [PREFIX])
        ax.axhline(1, color=INK, ls=":", lw=.75)
        ax.axvline(dims.index(actual), ymin=.23, color=RED, ls=":", lw=.9, label=r"Prefix $D^*$")
        ax.plot(x, rt.speed(g, TOPOLOGY), color=BLUE, marker="o",
                label="Measured over faster of IVMe, Degen.")
        ax.plot(x, rt.speed(g, TOPOLOGY, True), color=GRAY, ls="--", marker="s",
                markerfacecolor="white", label="Predicted over faster of IVMe, Degen.")
        ax.plot(x, rt.speed(g, [PREFIX]), color=RED, marker="D", markersize=3.4,
                label="Measured over Prefix")
        ax.plot(x, rt.speed(g, ["oracle_freq"]), color=GREEN, ls="-.", marker="^",
                markerfacecolor="white", label="Measured over oracle")
        ax.set_xticks(x, dims)
        ax.set(xlim=(-.35, len(dims)-.60), ylim=(.24, 2), yticks=[.5, 1, 1.5, 2])
        ax.text(.96, .06, f"MAPE {rt.mape(g):.2f}%",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color=INK,
                zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    fig.text(.52, .027, r"Payload dimension $D$ (FP32, AVX-512F)",
             ha="center", va="bottom", fontsize=7.8)
    legend(fig, *first.lines[2:], first.lines[1], columnspacing=1.25)
    export(fig, "fig3_mvec_crossover")


def fig4_model_parity_and_bonus():
    rt = Runtime(GRAPHS)
    bonus = {(r["graph"], int(r["aggregates"])): float(r["static_over_method"])
             for r in read_csv(R3 / "bonus_summary.csv") if r["method"] == "hf_fifo"}
    fig = canvas()
    a = panel(fig, 32, 133, "(a) Runtime parity", grid="both")
    a.set_aspect("equal", adjustable="box")
    shapes = [(GRAY, "^", True), (BLUE, "s", False), (GREEN, "o", False),
              (INK, "D", True)]
    values, markers = [], []
    for (g, label), (color, shape, filled) in zip(GRAPHS.items(), shapes):
        xy = np.array([(rt.observed[g, m, d], rt.predicted[g, m, d])
                       for m in MODEL_METHODS for d in rt.dims])
        values.extend(xy.ravel())
        markers.append(a.scatter(*xy.T, marker=shape, s=10, linewidth=.55,
                                 facecolor=color if filled else "white",
                                 edgecolor=color, zorder=4, label=label))
    interval = np.array([min(values)*.45, max(values)*1.30])
    pct = MAPE_TARGET_PCT
    band = a.fill_between(interval, (1-pct/100)*interval, (1+pct/100)*interval,
                          color="#E8ECF2", lw=0, label=f"±{pct:g}%")
    parity, = a.plot(interval, interval, color=RED, lw=.85, label=r"$y=x$")
    a.set(xscale="log", yscale="log", xlim=interval, ylim=interval,
          xlabel="Measured median (s)", ylabel="Predicted runtime (s)")
    for axis in (a.xaxis, a.yaxis):
        log_ticks(axis)

    b = panel(fig, 185, 500, "(b) Scalar aggregate ablation")
    x = np.arange(len(GRAPHS))
    pair = []
    for n, shift, color, hatch in [(1, -.135, "#C2C9D1", "///"), (4, .135, BLUE, "")]:
        values = [bonus[g, n] for g in GRAPHS]
        pair.append(b.bar(x+shift, values, .25, color=color, hatch=hatch, **BAR_EDGE,
                          label=f"{n} aggregate" + ("s" if n > 1 else "")))
    baseline = b.axhline(1, color=RED, ls="--", lw=1, label="1×")
    b.set_xticks(x, GRAPHS.values())
    b.set(ylabel="HF-FIFO / Degeneracy", ylim=(0, 1.4),
          yticks=np.arange(0, 1.41, .25))
    legend(fig, *markers, parity, band, *pair, baseline, columnspacing=1.25)
    export(fig, "fig4_model_parity_bonus")


def policy_data():
    """Pair every elapsed time with FIFO measured within the same replay."""
    summary = {(r["graph"], r["method"]): r for r in read_csv(R2 / "locality_summary.csv")}
    control = read_csv(RUNS / "rev1_lru_control_20261220" / "lru_control.csv")
    records = {(r["graph"], int(r["k"]), r["method"]): r for r in control}
    assert len(control) == len(records) == 24
    capacity, rows = [], []
    for g in GRAPHS:
        chronological = {r["method"]: r for r in read_csv(R2 / f"{g}_touch.csv")
                         if r["shuffle"] == "0"}
        bulk = read_csv(R2 / f"{g}_times.csv")
        alpha = int(chronological["hf_fifo_a"]["k"])
        for m in ("hf_fifo_a", "hf_fifo", "hf_fifo_4a", "hf_mark_ts_a", "hf_mark_ts"):
            r, s = chronological[m], summary[g, m]
            assert r["m1"] == s["original"] and r["max"] == s["max"]
            trials = [t for t in bulk if t["method"] == m]
            assert len(trials) == 5 and all(t["updates"] == r["updates"] for t in trials)
            assert np.median([float(t["seconds"]) for t in trials]) == float(s["median_s"])
        fifo = [chronological[m] for m in ("hf_fifo_a", "hf_fifo", "hf_fifo_4a")]
        assert [int(r["k"]) for r in fifo] == [alpha, 2*alpha, 4*alpha]
        peak = np.array([int(r["max"]) for r in fifo])
        means = np.array([int(r["m1"])/int(r["updates"]) for r in fifo])
        capacity.append((peak/peak[0], 100*(1-means/means[0])))
        for k, suffix in ((alpha, "_a"), (2*alpha, "")):
            methods = ("hf_fifo", "hf_mark_ts", "hf_lru_ts")
            values = [records[g, k, m] for m in methods]
            for m, r in zip(methods, values):
                assert r["updates"] == fifo[0]["updates"]
                assert int(r["alpha"]) == alpha
                assert np.median([float(r[f"seconds{i}"]) for i in range(1, 6)]) == float(r["median_seconds"])
                if m != "hf_lru_ts":
                    orig = chronological[m+suffix]
                    assert orig["m1"] == r["m1"] and orig["max"] == r["peak_m1"]
            saved = [100*(1-int(r["m1"])/int(values[0]["m1"])) for r in values[1:]]
            time = [float(r["median_seconds"])/float(values[0]["median_seconds"]) for r in values[1:]]
            time.append(float(summary[g, "hf_mark_ts"+suffix]["median_s"]) /
                        float(summary[g, "hf_fifo"+suffix]["median_s"]))
            scans = [int(r["inspections"]) for r in values]
            assert scans[0] == 0 and scans[2] == k*int(values[2]["evictions"])
            rows.append((saved, time, scans[1:]))
    return capacity, rows


def fig5_capacity_and_policy():
    capacity, rows = policy_data()
    fig = canvas(1.90)
    a = panel(fig, 29, 148, "(a) HF-FIFO capacity", bottom=26, grid="both")
    b = panel(fig, 184, 273, "(b) Mean M1", bottom=26, grid="x")
    c = panel(fig, 285, 378, "(c) Bulk runtime", bottom=26, grid="x")
    d = panel(fig, 389, 501, "(d) Victim inspections", bottom=26)
    shapes = [(GRAY, "^"), (BLUE, "s"), (GREEN, "o"), (INK, "D")]
    handles = []
    for label, (color, shape), (x, y) in zip(GRAPHS.values(), shapes, capacity):
        a.plot(x, y, color=color, lw=.8)
        for i in (1, 2):
            point, = a.plot(x[i], y[i], marker=shape, ms=2.95, mew=.50, color=color, ls="none",
                            mfc="white" if i == 1 else color, zorder=4, label=label)
            if i == 1:
                handles.append(point)
    a.plot(1, 0, color=INK, marker="o", ms=3.5, zorder=4)
    a.text(1.06, 0, r"$K=\alpha$", va="center")
    a.text(1.22, 19, r"$2\alpha$", ha="center")
    a.text(1.82, 9, r"$4\alpha$", ha="center")
    a.set(xlim=(.96, 1.96), ylim=(-1.8, 24), yticks=range(0, 21, 5),
          xticks=np.arange(1, 2, .2), xlabel=r"Peak M1 relative to $K=\alpha$ (×)",
          ylabel="Mean M1 reduction (%)")

    labels = [rf"{g} ${k}\alpha$" for g in ("WT", "SU", "AU", "SO") for k in ("", "2")]
    for ax in (b, c, d):
        ax.set(ylim=(-.55, 7.55))
        ax.set_yticks(range(8), labels if ax is b else [])
        ax.tick_params(axis="y", length=0, labelsize=6.5)
        for y in (0, 4):
            ax.axhspan(y-.5 if y else -.55, y+1.5, facecolor="#EDF2F7", ec="none", zorder=-1)
    b.set(xlim=(0, 5.35), xticks=range(6), xlabel="Reduction over FIFO (%)")
    c.set(xlim=(1.4, 3.6), xticks=np.arange(1.5, 3.6, .5), xlabel="Time / FIFO time (×)")
    d.set(xlim=(0, 2), xlabel="Total candidates examined")
    d.grid(False)
    d.set_xticks([.5, 1.5], ["HF-Mark", "HF-LRU"])
    d.tick_params(axis="x", length=0)
    d.axvline(1, lw=.45, color=GRAY)

    styles = [(BLUE, "o", "HF-Mark"), (RED, "s", "HF-LRU"),
              (INK, "+", "HF-Mark (full-suite replay)")]
    for i, (saved, time, scans) in enumerate(rows):
        b.plot(saved, [i, i], color=GRAY, lw=.7)
        for j, (color, shape, label) in enumerate(styles):
            style = dict(color=color, marker=shape, ls="none", zorder=4,
                         ms=2.5, mew=.68 if j == 2 else .34)
            if j < 2:
                b.plot(saved[j], i, **style)
                d.text(.94+j, i, f"{scans[j]:,}", ha="right", va="center", fontsize=6.5)
            point, = c.plot(time[j], i+(0, -.32, .32)[j], label=label, **style)
            if i == 0:
                handles.append(point)
    legend(fig, *handles, columnspacing=1.1, handlelength=1.35, markerscale=1.20)
    export(fig, "fig5_capacity_policy")


def fig6_model_residuals():
    methods = {"hf_fifo": ("HF-FIFO", BLUE, ""), "ivme_static": ("IVMe", "white", "///"),
               "static_degen": ("Degeneracy", GRAY, "..."),
               PREFIX: ("Prefix", RED, "")}
    rt = Runtime(GRAPHS)
    dims, mape = rt.dims, rt.mape()
    assert tuple(methods) == MODEL_METHODS
    fig = canvas(1.65)
    x = np.arange(len(dims))
    handles = []
    for i, (g, label) in enumerate(GRAPHS.items()):
        left = 30 + 119*i
        ax = panel(fig, left, left+111, f"({chr(97+i)}) {label}", bottom=25)
        ax.axhline(0, color=INK, lw=.6, zorder=.8)
        for j, (m, (name, color, hatch)) in enumerate(methods.items()):
            bars = ax.bar(x+(j-1.5)*.22, [rt.errors[g, m, d] for d in dims], .18, color=color,
                          hatch=hatch, label=name, **BAR_EDGE)
            if i == 0:
                handles.append(bars)
        ax.set_xticks(x, dims)
        ax.set(xlim=(-.55, len(dims)-.45), ylim=(-53, 14), yticks=range(-50, 11, 10))
        if i == 0:
            ax.set_ylabel("Signed error (%)")
        else:
            ax.tick_params(labelleft=False)
    legend(fig, *handles)
    fig.text(.52, .026, rf"Payload dimension $D$      Pooled MAPE {mape:.2f}% "
             f"({MAPE_TARGET_PCT:g}% reference)", ha="center", va="bottom", fontsize=7.8)
    export(fig, "fig6_model_residuals")


if __name__ == "__main__":
    with mpl.rc_context(STYLE):
        fig1_dichotomy_and_tightness()
        fig2_locality_and_tails()
        fig3_mvec_crossover()
        fig4_model_parity_and_bonus()
        fig5_capacity_and_policy()
        fig6_model_residuals()
