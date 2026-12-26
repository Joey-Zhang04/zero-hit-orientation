#!/usr/bin/env python3
"""Generate the six tables from the measurements and finite verification results."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
TAB_DIR = WS / "manuscript" / "tables"
sys.path.insert(0, str(TAB_DIR.parent))
from runtime_data import PREFIX, TOPOLOGY, Runtime

R1 = WS / "runs" / "exec_exp001_invariants_20261219" / "plot_data"
R2 = WS / "runs" / "exec_exp002_locality_20261219" / "plot_data"
R3 = WS / "runs" / "exec_exp003_mvec_crossover_20261219" / "plot_data"

GRAPH_ORDER = ["wiki", "super", "askubuntu", "stackoverflow"]
GRAPH_NAMES = {
    "wiki": "Wiki-Talk",
    "super": "Super User",
    "askubuntu": "Ask Ubuntu",
    "stackoverflow": "Stack Overflow",
    "mathoverflow": r"MathOverflow$^{\dagger}$",
}


def read_csv(p: Path) -> list[dict[str, str]]:
    with p.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def gmean(vals: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def write_table(
    name: str,
    label: str,
    caption: str,
    columns: str,
    header: list[str],
    body: list[list[str] | tuple[str, list[str]]],
    *,
    wide: bool = False,
    fontsize: str | None = None,
    tabcolsep: str = "3.5pt",
    stretch: str = "0.95",
) -> None:
    env = "table*" if wide else "table"
    width = r"\textwidth" if wide else r"\columnwidth"
    size = fontsize or (r"\footnotesize" if wide else r"\footnotesize")
    out = [
        rf"\begin{{{env}}}[t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{tab:{label}}}",
        size,
        rf"\setlength{{\tabcolsep}}{{{tabcolsep}}}",
        rf"\renewcommand{{\arraystretch}}{{{stretch}}}",
        rf"\begin{{tabularx}}{{{width}}}{{{columns}}}",
        r"\toprule",
        *header,
        r"\midrule",
    ]
    for item in body:
        if not item:
            out.append(r"\midrule")
            continue
        if isinstance(item, tuple):
            color, row = item
            out.append(rf"\rowcolor{{{color}}}")
        else:
            row = item
        if len(row) != len(columns):
            raise ValueError(f"{name}: wrong cell count")
        out.append(" & ".join(row) + r" \\")
    out.extend([r"\bottomrule", r"\end{tabularx}", rf"\end{{{env}}}", ""])
    (TAB_DIR / f"{name}.tex").write_text("\n".join(out), encoding="utf-8")


def ratio(value: float, *, bold: bool = False, digits: int = 2) -> str:
    txt = f"{value:.{digits}f}"
    if bold:
        txt = rf"\textbf{{{txt}}}"
    return txt + r"$\times$"


def tab_graphs() -> None:
    rows = {r["graph"]: r for r in read_csv(R2 / "graphs.csv")}
    benchmark = {r["graph"] for r in read_csv(R3 / "runtime_summary.csv")}
    assert benchmark == set(GRAPH_ORDER)
    assert rows.keys() == benchmark | {"mathoverflow"}
    body: list[list[str] | tuple[str, list[str]]] = []
    for g in [*GRAPH_ORDER, "mathoverflow"]:
        r = rows[g]
        assert int(r["updates"]) == 2 * (int(r["events"]) - int(r["cut"]))
        cells = [
            GRAPH_NAMES[g],
            *(f"{int(r[k]):,}" for k in ("events", "vertices", "edges", "alpha")),
        ]
        if g not in benchmark:
            body.append([])
            body.append(("pvldbSub", cells))
        else:
            body.append(cells)
    so = rows["stackoverflow"]
    write_table(
        "tab_graphs",
        "graphs",
        r"Temporal inputs, role-specific vertices, prefix edges and degeneracy. "
        rf"Stack Overflow uses the first {int(so['events']):,} of {int(so['source_events']):,} "
        r"events by time. $^{\dagger}$Supplemental trace outside the four primary graphs "
        r"(scalar locality and Section~\ref{sec:ext-eval}).",
        "Xrrrr",
        [r"\textbf{Graph} & \textbf{Events} & \textbf{$|V|$} & \textbf{$|E|$} & \textbf{$\alpha$} \\"],
        body,
        fontsize=r"\footnotesize",
        tabcolsep="4.5pt",
        stretch="1.0",
    )


def tab_verification() -> None:
    inv = read_csv(R1 / "invariants.csv")
    opt = read_csv(R1 / "opt.csv")
    dyn = read_csv(R1 / "dynamic_opt.csv")
    cyclic = read_csv(R1 / "cyclic.csv")
    rational = json.loads((R1 / "rational.json").read_text())
    degrees = {int(r["d"]) for r in read_csv(R1 / "adversary_summary.csv")}
    assert degrees == {r["d"] for r in rational}
    assert all(r["cycles"] == r["d"] + 65 for r in rational)
    pairs = sum(int(r["sequences"]) for r in opt)
    starts = sum(int(r["sequences"]) * int(r["starts"]) for r in opt)
    assert not any(int(r["violations"]) for r in opt)
    assert all(int(r["work"]) * int(r["rhs_den"]) <= int(r["rhs_num"]) for r in dyn)
    assert all(not int(r["incoming_reads"]) and not int(r["hit_reads"]) for r in inv + dyn)

    def n(rows, field):
        return f"{sum(int(r[field]) for r in rows):,}"

    write_table(
        "tab_verification",
        "verification",
        r"Finite verification by test and unit of analysis. "
        r"Invariant counts exclude the adversarial and dynamic tests.",
        "lXr",
        [r"\textbf{Suite} & \textbf{Unit} & \textbf{Count} \\"],
        [
            [r"\textbf{Invariants}", "States inspected", n(inv, "checks")],
            ["", "Hits", n(inv, "hits")],
            ("pvldbSub", [r"\textbf{Static DP}", "Regimes", str(len(opt))]),
            ("pvldbSub", ["", "Sequence--regime pairs", f"{pairs:,}"]),
            ("pvldbSub", ["", "Cases across starts", f"{starts:,}"]),
            [r"\textbf{Dynamic DP}", "Final states retained", str(len(dyn))],
            ["", "Prefixes checked", n(dyn, "checks")],
            ["", "Evictions", n(dyn, "evictions")],
            ["", "Full-cache home switches", n(dyn, "full_switch")],
            ("pvldbSub", [r"\textbf{Cyclic stars}", "Constructions", str(len(cyclic))]),
            ("pvldbSub", ["", "DP cross-checks", n(cyclic, "dp_crosscheck")]),
            [r"\textbf{Rational analysis}", "Adversary degrees", str(len(degrees))],
        ],
        fontsize=r"\scriptsize",
        tabcolsep="4.5pt",
        stretch="0.97",
    )


def tab1_adversary() -> None:
    rows = read_csv(R1 / "adversary_summary.csv")
    by_dp = {(int(r["d"]), r["policy"]): r for r in rows}
    ds = sorted({int(r["d"]) for r in rows})
    seeds, = {int(r["trials"]) for r in rows if r["policy"] in ("random", "mark_ts")}
    body: list[list[str] | tuple[str, list[str]]] = []
    for d in ds:
        fifo, rand, mark = [by_dp[d, policy] for policy in ("fifo", "random", "mark_ts")]
        d_str = rf"\textbf{{{d}}}" if d == ds[-1] else str(d)
        cells = [
            d_str,
            f"{float(fifo['post_start_m1_ratio']):.3f}",
            rf"{float(rand['post_start_m1_ratio']):.3f} $\pm$ {float(rand['post_start_sd']):.3f}",
            rf"\textbf{{{float(mark['post_start_m1_ratio']):.3f}}} $\pm$ {float(mark['post_start_sd']):.3f}",
            f"{float(fifo['harmonic']):.3f}",
        ]
        if d == ds[-1]:
            body.append(("pvldbHi", cells))
        elif d == 4:
            body.append(("pvldbSub", cells))
        else:
            body.append(cells)
    write_table(
        "tab1_adversary",
        "adversary",
        r"Rotating star at $K=d$. Work per post-start phase divided by two "
        rf"(mean $\pm$ SD over {seeds} seeds for randomized policies) tracks $H_d$ for HF-Mark.",
        "Xrrrr",
        [r"\textbf{$d$} & \textbf{HF-FIFO} & \textbf{HF-Rand} & \textbf{HF-Mark} & \textbf{$H_d$} \\"],
        body,
        fontsize=r"\footnotesize",
        tabcolsep="5pt",
        stretch="1.0",
    )


def tab2_locality() -> None:
    g_rows = {r["graph"]: r for r in read_csv(R2 / "graphs.csv")}
    l_rows = {(r["graph"], r["method"]): r for r in read_csv(R2 / "locality_summary.csv")}
    static = ["static_degen", "ivme_static", "static_degree", "prefix_freq_static"]
    body: list[list[str] | tuple[str, list[str]]] = []
    ratios_acc: list[list[float]] = [[] for _ in range(7)]
    tot_upd, tot_m1 = 0, 0
    for idx, g in enumerate(GRAPH_ORDER):
        gr, fifo = g_rows[g], l_rows[g, "hf_fifo"]
        upd, fm1 = int(gr["updates"]), int(fifo["original"])
        tot_upd += upd
        tot_m1 += fm1
        vals = [
            *(float(l_rows[g, m]["original"]) / fm1 for m in static),
            float(fifo["shuffle_ratio"]),
            float(l_rows[g, "oracle_freq"]["original"]) / fm1,
            float(l_rows[g, "unbounded_flip"]["max"]) / float(fifo["max"]),
        ]
        for k, v in enumerate(vals):
            ratios_acc[k].append(v)
        cells = [
            GRAPH_NAMES[g],
            f"{upd:,}",
            gr["alpha"],
            f"{fm1:,}",
            *(ratio(v) for v in vals[:-1]),
            ratio(vals[-1], bold=True),
        ]
        body.append(("pvldbSub", cells) if idx % 2 == 1 else cells)
    body.append([])
    body.append((
        "pvldbHi",
        [
            r"\textbf{Total / Geo. mean}",
            f"{tot_upd:,}",
            "---",
            f"{tot_m1:,}",
            *(ratio(gmean(col), bold=True) for col in ratios_acc),
        ],
    ))
    write_table(
        "tab2_locality",
        "locality",
        r"Locality at $K=2\alpha$. Work ratios divide each comparator's $\CostMone$ by FIFO's "
        r"on the original trace. The last column compares peak work per update for Unbounded Flip and FIFO.",
        "Xrrrrrrrrrr",
        [
            r" & \multicolumn{3}{c}{\textbf{Held-out trace}} & \multicolumn{6}{c}{\textbf{Work relative to FIFO}} & \textbf{Peak work} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-10}\cmidrule(lr){11-11}",
            r"\textbf{Graph} & Updates & $\alpha$ & FIFO $\CostMone$ & Degen. & IVMe & Degree & Prefix & "
            r"Shuffle median & Oracle & Flip/FIFO \\",
        ],
        body,
        wide=True,
        fontsize=r"\footnotesize",
        tabcolsep="5.2pt",
        stretch="0.91",
    )


def tab3_mvec_crossover() -> None:
    rt = Runtime(GRAPH_ORDER)
    locality = {(r["graph"], r["method"]): r for r in read_csv(R2 / "locality_summary.csv")}
    body: list[list[str] | tuple[str, list[str]]] = []
    sp_acc: list[list[float]] = [[], [], []]
    mape3, mape4, flip_all, peaks = [], [], [], []
    for idx, g in enumerate(GRAPH_ORDER):
        def crossover(methods):
            pred = rt.crossing(g, methods, True)
            obs = rt.crossing(g, methods)
            assert obs is not None
            prediction = str(pred) if pred else rf"(>{max(rt.dims)})"
            return rf"${prediction}/{obs}$"

        sp_vals = [rt.speed(g, methods)[-1] for methods in (TOPOLOGY, [PREFIX], ["oracle_freq"])]
        for k, v in enumerate(sp_vals):
            sp_acc[k].append(v)
        m3, m4 = rt.mape(g, False), rt.mape(g, True)
        mape3.append(m3)
        mape4.append(m4)
        gain = [1 / r for r in rt.speed(g, ["unbounded_flip"])]
        flip_all.extend(gain)
        peak = int(locality[g, "unbounded_flip"]["max"]) / int(locality[g, "hf_fifo"]["max"])
        peaks.append(peak)
        cells = [
            GRAPH_NAMES[g],
            crossover(TOPOLOGY),
            crossover([PREFIX]),
            ratio(sp_vals[0], bold=True, digits=3),
            ratio(sp_vals[1], bold=True, digits=3),
            ratio(sp_vals[2], digits=3),
            rf"{m3:.2f}\%",
            rf"{m4:.2f}\%",
            rf"{min(gain):.3f}--{max(gain):.3f}$\times$",
            ratio(peak),
        ]
        body.append(("pvldbSub", cells) if idx % 2 == 1 else cells)
    body.append([])
    body.append((
        "pvldbHi",
        [
            r"\textbf{Geo. mean / Pooled}",
            "---",
            "---",
            ratio(gmean(sp_acc[0]), bold=True, digits=3),
            ratio(gmean(sp_acc[1]), bold=True, digits=3),
            ratio(gmean(sp_acc[2]), digits=3),
            rf"\textbf{{{sum(mape3)/len(mape3):.2f}\%}}",
            rf"\textbf{{{sum(mape4)/len(mape4):.2f}\%}}",
            ratio(gmean(flip_all), digits=3),
            ratio(gmean(peaks), bold=True),
        ],
    ))
    write_table(
        "tab3_crossover",
        "crossover",
        r"Predicted/observed crossovers and HF-FIFO throughput ratios. Topology is the faster of "
        r"Degeneracy and IVMe. MAPE covers those two and HF-FIFO, then Prefix. "
        r"Unbounded Flip uses all widths for throughput and full scalar traces for peak work.",
        "Xrrrrrrrrr",
        [
            r" & \multicolumn{2}{c}{\textbf{Pred./obs.\ $\Dstar$}} "
            r"& \multicolumn{3}{c}{\textbf{HF-FIFO at $D=512$ over}} "
            r"& \multicolumn{2}{c}{\textbf{MAPE}} & \multicolumn{2}{c}{\textbf{Unbounded Flip / HF-FIFO}} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
            r"\textbf{Graph} & Topology & Prefix & Topology & Prefix & Oracle & Three & Four "
            r"& Throughput & Peak M1 \\",
        ],
        body,
        wide=True,
        fontsize=r"\footnotesize",
        tabcolsep="4.8pt",
        stretch="0.91",
    )


def tab4_scalar_and_bonus() -> None:
    l_rows = {(r["graph"], r["method"]): r for r in read_csv(R2 / "locality_summary.csv")}
    rt = {(r["graph"], int(r["D"]), r["method"]): r for r in read_csv(R3 / "runtime_summary.csv")}
    bn = {(r["graph"], int(r["aggregates"]), r["method"]): r for r in read_csv(R3 / "bonus_summary.csv")}
    body: list[list[str] | tuple[str, list[str]]] = []
    acc: list[list[float]] = [[] for _ in range(5)]
    for idx, g in enumerate(GRAPH_ORDER):
        r = rt[g, 1, "hf_fifo"]
        vals = [
            float(l_rows[g, "static_degen"]["median_s"]) / float(l_rows[g, "hf_fifo"]["median_s"]),
            float(r["static_degen_over_method"]),
            float(r["ivme_static_over_method"]),
            *(float(bn[g, a, "hf_fifo"]["static_over_method"]) for a in (1, 4)),
        ]
        for k, v in enumerate(vals):
            acc[k].append(v)
        cells = [
            GRAPH_NAMES[g],
            *(ratio(v) for v in vals[:-1]),
            ratio(vals[-1], bold=vals[-1] >= 1.0),
        ]
        body.append(("pvldbSub", cells) if idx % 2 == 1 else cells)
    body.append([])
    gmeans = [gmean(col) for col in acc]
    body.append((
        "pvldbHi",
        [
            r"\textbf{Geo. mean}",
            *(ratio(v) for v in gmeans[:-1]),
            ratio(gmeans[-1], bold=gmeans[-1] >= 1.0),
        ],
    ))
    write_table(
        "tab4_scalar_bonus",
        "scalar",
        r"Scalar throughput of $\AlgFIFOa$ over Static Degeneracy unless marked IVMe; "
        r"HF-FIFO loses every single-sum case.",
        "Xrrrrr",
        [
            r" & \textbf{Integer} & \multicolumn{2}{c}{\textbf{$D=1$}} & \multicolumn{2}{c}{\textbf{Ablation}} \\",
            r"\cmidrule(lr){2-2}\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
            r"\textbf{Graph} & Degen. & Degen. & IVMe & 1 sum & 4 sums \\",
        ],
        body,
        fontsize=r"\footnotesize",
        tabcolsep="3.5pt",
        stretch="0.92",
    )


if __name__ == "__main__":
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    tab_graphs()
    tab_verification()
    tab1_adversary()
    tab2_locality()
    tab3_mvec_crossover()
    tab4_scalar_and_bonus()
    print("Generated six LaTeX tables.")
