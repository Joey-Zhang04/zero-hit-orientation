#!/usr/bin/env python3
"""Generate complete Appendix F tables for the technical report from runs/exp_ext_20261226."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

WS = Path(__file__).resolve().parents[2]
EXT = WS / "runs" / "exp_ext_20261226"
OUT = WS / "manuscript" / "tables" / "tab_ext_appendix.tex"

GRAPHS = [
    ("wiki", "Wiki-Talk"),
    ("super", "Super User"),
    ("askubuntu", "Ask Ubuntu"),
    ("stackoverflow", "Stack Overflow"),
]


def load(name: str) -> list[dict[str, str]]:
    with (EXT / name).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    lines: list[str] = []

    # Table A1: Tail latency + Memory/Build + Wide-Vector Policy at D=512
    tail = {(r["graph"], r["method"]): r for r in load("tail_latency.csv") if int(r["D"]) == 512}
    pol = {(r["graph"], r["method"]): r for r in load("vec_policy_cap.csv") if int(r["D"]) == 512}

    lines += [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Extended AVX-512F systems measurements at $D=512$: per-update wall-clock quantiles ($\mu$s) and spikes $>100\,\mu$s, replacement/capacity time ratios over HF-FIFO$_{2\alpha}$, layout memory (MiB), and build time (ms).}",
        r"\label{tab:ext-systems}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{5.0pt}",
        r"\renewcommand{\arraystretch}{0.95}",
        r"\begin{tabularx}{\textwidth}{Xrrrrrrrrrrr}",
        r"\toprule",
        r" & \multicolumn{3}{c}{\textbf{p50 ($\mu$s)}} & \multicolumn{3}{c}{\textbf{p99.99 ($\mu$s) / $>100\,\mu$s}} & \multicolumn{3}{c}{\textbf{Time / FIFO$_{2\alpha}$}} & \multicolumn{2}{c}{\textbf{FIFO Layout}} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-12}",
        r"\textbf{Graph} & Prefix & FIFO & Flip & Prefix & FIFO & Flip & $4\alpha$ & Mark & LRU & MiB & Build (ms) \\",
        r"\midrule",
    ]
    for idx, (g, lab) in enumerate(GRAPHS):
        tp, tf, tfl = tail[g, "prefix_freq_static"], tail[g, "hf_fifo"], tail[g, "unbounded_flip"]
        pf = float(pol[g, "hf_fifo"]["median_seconds"])
        r4a = float(pol[g, "hf_fifo_4a"]["median_seconds"]) / pf
        rmk = float(pol[g, "hf_mark_ts"]["median_seconds"]) / pf
        rlr = float(pol[g, "hf_lru_ts"]["median_seconds"]) / pf
        lmb = float(pol[g, "hf_fifo"]["layout_bytes"]) / (1024 ** 2)
        bms = float(pol[g, "hf_fifo"]["build_seconds"]) * 1e3
        if g == "stackoverflow":
            lines.append(r"\rowcolor{pvldbHi}")
        elif idx % 2 == 1:
            lines.append(r"\rowcolor{pvldbSub}")
        lines.append(
            f"{lab} & {float(tp['p50_ns'])/1e3:.2f} & {float(tf['p50_ns'])/1e3:.2f} & {float(tfl['p50_ns'])/1e3:.2f} "
            f"& {float(tp['p9999_ns'])/1e3:.1f} / {int(tp['gt_100us'])} "
            f"& {float(tf['p9999_ns'])/1e3:.1f} / {int(tf['gt_100us'])} "
            f"& {float(tfl['p9999_ns'])/1e3:.1f} / {int(tfl['gt_100us'])} "
            f"& {r4a:.3f}$\\times$ & {rmk:.3f}$\\times$ & {rlr:.3f}$\\times$ "
            f"& {lmb:.1f} & {bms:.1f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabularx}", r"\end{table*}", ""]

    # Table A2: Hardware PMU Counters at D=512
    pmu_raw = defaultdict(list)
    for r in load("pmu_counters.csv"):
        if int(r["D"]) == 512:
            pmu_raw[r["graph"], r["method"]].append(r)

    lines += [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{User-space hardware PMU medians over three repeats at $D=512$ (Intel Xeon Platinum 8336C, 54\,MiB L3 per socket).}",
        r"\label{tab:ext-pmu}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{6.5pt}",
        r"\renewcommand{\arraystretch}{0.95}",
        r"\begin{tabularx}{\textwidth}{Xrrrrrrrrrr}",
        r"\toprule",
        r" & \textbf{Payload} & \multicolumn{3}{c}{\textbf{IPC}} & \multicolumn{3}{c}{\textbf{LLC misses / update}} & \multicolumn{3}{c}{\textbf{LLC misses / traversal}} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
        r"\textbf{Graph} & (MiB) & IVMe & Prefix & FIFO & IVMe & Prefix & FIFO & IVMe & Prefix & FIFO \\",
        r"\midrule",
    ]
    for g, lab in [("synthetic_burst", "Synthetic (burst)"), *GRAPHS]:
        pmb = float(pmu_raw[g, "hf_fifo"][0]["payload_bytes"]) / (1024 ** 2)
        def med(m, col): return median(float(x[col]) for x in pmu_raw[g, m])
        if g in ("synthetic_burst", "super"):
            lines.append(r"\rowcolor{pvldbSub}")
        elif g == "stackoverflow":
            lines.append(r"\rowcolor{pvldbHi}")
        lines.append(
            f"{lab} & {pmb:.1f} "
            f"& {med('ivme_static','ipc'):.3f} & {med('prefix_freq_static','ipc'):.3f} & {med('hf_fifo','ipc'):.3f} "
            f"& {med('ivme_static','llc_per_update'):.1f} & {med('prefix_freq_static','llc_per_update'):.1f} & {med('hf_fifo','llc_per_update'):.1f} "
            f"& {med('ivme_static','llc_per_trav'):.2f} & {med('prefix_freq_static','llc_per_trav'):.2f} & {med('hf_fifo','llc_per_trav'):.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabularx}", r"\end{table*}", ""]

    # Table A3: Dynamic Streams (D=64) + Periodic-Prefix (D=512)
    ds = {(r["graph"], r["regime"], r["method"]): r for r in load("dynamic_stream.csv") if int(r["D"]) == 64}
    pp = {(r["graph"], r["method"], int(r["window"])): r for r in load("periodic_prefix.csv") if int(r["D"]) == 512}
    lines += [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{End-to-end dynamic topology streams ($D=64$, 3-repeat medians) and Periodic-Prefix re-orientation ($D=512$, 5-repeat medians).}",
        r"\label{tab:ext-dyn-pp}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\renewcommand{\arraystretch}{0.95}",
        r"\begin{tabularx}{\textwidth}{Xrrrrrrrrrr}",
        r"\toprule",
        r" & \multicolumn{5}{c}{\textbf{Dynamic sliding-window ($D=64$)}} & \multicolumn{5}{c}{\textbf{Periodic-Prefix ($D=512$, seconds)}} \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
        r"\textbf{Graph} & Ins / Era & FIFO (s) & Deg./FIFO & Home/FIFO & Peak Flip/FIFO & FIFO & $W{=}1$M (upd/tot) & $W{=}500$K (upd/tot) & $W{=}100$K (upd/tot) & Slowdown \\",
        r"\midrule",
    ]
    for idx, (g, lab) in enumerate(GRAPHS):
        df, di, dh, dfl = (ds[g, "sliding_window", m] for m in ("dyn_hf_fifo", "dyn_ivme", "dyn_static_home", "dyn_unbounded_flip"))
        pf = float(pp[g, "hf_fifo", 0]["total_seconds"])
        p1m = pp[g, "periodic_prefix", 1000000]
        p500 = pp[g, "periodic_prefix", 500000]
        p100 = pp[g, "periodic_prefix", 100000]
        if g == "stackoverflow":
            lines.append(r"\rowcolor{pvldbHi}")
        elif idx % 2 == 1:
            lines.append(r"\rowcolor{pvldbSub}")
        lines.append(
            f"{lab} & {int(df['edge_inserts'])//1000}K / {int(df['edge_erases'])//1000}K "
            f"& {float(df['total_seconds']):.2f} & {float(di['total_seconds'])/float(df['total_seconds']):.2f}$\\times$ "
            f"& {float(dh['total_seconds'])/float(df['total_seconds']):.2f}$\\times$ "
            f"& {int(dfl['peak_m1'])}/{int(df['peak_m1'])} "
            f"& {pf:.2f} "
            f"& {float(p1m['update_seconds']):.2f}/{float(p1m['total_seconds']):.2f} "
            f"& {float(p500['update_seconds']):.2f}/{float(p500['total_seconds']):.2f} "
            f"& {float(p100['update_seconds']):.2f}/{float(p100['total_seconds']):.2f} "
            f"& {float(p100['total_seconds'])/pf:.2f}$\\times$ \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabularx}", r"\end{table*}", ""]

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
