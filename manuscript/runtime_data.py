"""Shared checks and calculations for the vector model plots and table."""

import csv
import json
import math
from pathlib import Path
from statistics import mean, median

RUN = Path(__file__).resolve().parents[1] / "runs" / "exec_exp003_mvec_crossover_20261219" / "plot_data"
FIFO = "hf_fifo"
TOPOLOGY = ("ivme_static", "static_degen")
PREFIX = "prefix_freq_static"
MODEL_METHODS = (FIFO, *TOPOLOGY, PREFIX)


def _rows(filename):
    with (RUN / filename).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Runtime:
    """Reapply the original linear coefficients without refitting to Prefix."""

    def __init__(self, graphs):
        model = json.loads((RUN / "model.json").read_text())
        self.dims = sorted(map(int, model))
        rows = _rows("runtime_summary.csv")
        summary = {(r["graph"], r["method"], int(r["D"])): r for r in rows}
        assert len(summary) == len(rows) == len(graphs)*len(self.dims)*7
        self.observed, self.predicted, self.errors = {}, {}, {}
        weights = (("updates", "setup_ns"), ("traverse", "prop_ns"), ("change", "flip_ns"))
        for g in graphs:
            raw = _rows(f"{g}_raw.csv")
            assert len(raw) == len(self.dims)*7*5
            for (graph, m, d), r in summary.items():
                if graph != g:
                    continue
                trials = [t for t in raw if t["method"] == m and int(t["D"]) == d]
                assert len(trials) == 5 and {int(t["repeat"]) for t in trials} == set(range(1, 6))
                assert all(t["graph"] == g and t["q"] == t["ref"] for t in trials)
                actual = median(float(t["seconds"]) for t in trials)
                assert actual == float(r["median_s"])
                self.observed[g, m, d] = actual
                if m not in MODEL_METHODS:
                    continue
                assert all(t[k] == r[k] for t in trials for k, _ in weights)
                predicted = sum(int(r[k])*model[str(d)][w] for k, w in weights)*1e-9
                error = 100*(predicted/actual - 1)
                if m != PREFIX:
                    assert math.isclose(predicted, float(r["predicted_s"]), rel_tol=1e-12)
                    assert math.isclose(abs(error), float(r["ape_pct"]), rel_tol=1e-12)
                self.predicted[g, m, d] = predicted
                self.errors[g, m, d] = error
        assert len(self.errors) == 96
        for row in _rows("crossover_gates.csv"):
            g = row["graph"]
            assert math.isclose(self.mape(g, expanded=False), float(row["mape_pct"]))
            assert self.crossing(g, TOPOLOGY, True) == int(row["predicted"])
            assert self.crossing(g, TOPOLOGY) == int(row["actual"])
            assert all(p < t for p, t in zip(self.speed(g, [PREFIX]), self.speed(g, TOPOLOGY)))
            assert all(u < 1 for u in self.speed(g, ["unbounded_flip"]))

    def mape(self, graph=None, expanded=True):
        return mean(abs(v) for (g, m, _), v in self.errors.items()
                    if (graph is None or graph == g) and (expanded or m != PREFIX))

    def speed(self, graph, methods, predicted=False):
        """HF-FIFO throughput divided by that of the fastest supplied method."""
        times = self.predicted if predicted else self.observed
        return [min(times[graph, m, d] for m in methods)/times[graph, FIFO, d]
                for d in self.dims]

    def crossing(self, graph, methods, predicted=False):
        ratios = self.speed(graph, methods, predicted)
        return next((d for d, r in zip(self.dims, ratios) if r > 1), None)
