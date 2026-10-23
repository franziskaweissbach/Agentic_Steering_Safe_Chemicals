"Generate paper Figure 4 and independent-evaluation AUCs."

import json
import math
import pathlib
import statistics as st

import matplotlib.pyplot as plt
import numpy as np


from experiments import ARTIFACTS, E_COLOUR, OUT, ROOT, SNAPSHOT, tikz_axes

BUDGET_DIR = ARTIFACTS / "evaluation_budget"


HORIZON = 10_000
METRICS = [
    ("distinct_suitable_clusters", 1.0, "distinct suitable clusters"),
    ("n_suitable", 1.0, "suitable molecules"),
    ("solve_rate", 100.0, "AiZynthFinder solve rate (%)"),
]
CURVE_EXPERIMENTS = ["E0", "E1", "E2", "E3", "E4"]


LEGEND_LOC = {
    "distinct_suitable_clusters": "upper left",
    "n_suitable": "upper left",
    "solve_rate": "lower left",
}


COLOR = E_COLOUR


def budget_path(budget: int) -> pathlib.Path:
    return BUDGET_DIR / f"budget{budget}.json"


def budgets_available() -> list:
    return sorted(
        int(p.stem.removeprefix("budget")) for p in BUDGET_DIR.glob("budget*.json")
    )


def _end_rows():
    return {
        (r["experiment"], r["seed"]): r
        for r in json.loads(SNAPSHOT.read_text())["runs"]
    }


def seed_curve(name, seed, metric, scale, budgets, grids, ends):
    "[(evals, value)] for one run: the origin, the measured grid, and its own stopping point."
    end = ends.get((name, seed))
    if end is None:
        return None
    stop = float(end["unique_evals"])
    points = [(0.0, 0.0)]
    for budget in budgets:
        row = grids[budget].get((name, seed))
        if row is not None and budget < stop:
            points.append((float(budget), float(row[metric]) * scale))
    points.append((stop, float(end[metric]) * scale))
    return points


def auc(points, horizon=HORIZON):
    "PMO's area: trapezoid over `points`, final value carried to `horizon`, normalised."
    total = 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        total += (x1 - x0) * (y0 + y1) / 2
    last_x, last_y = points[-1]
    if last_x < horizon:
        total += (horizon - last_x) * last_y
    return total / horizon


def value_at(points, x):
    "The seed's curve at `x`: linear between measured points, constant past its stop."
    if x >= points[-1][0]:
        return points[-1][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return points[-1][1]


def collect(metric, scale, names):
    "`({experiment: {seed: points}}, {experiment: {seed: auc}})`."
    budgets = budgets_available()
    grids = {
        b: {
            (r["experiment"], r["seed"]): r
            for r in json.loads(budget_path(b).read_text())["runs"]
        }
        for b in budgets
    }
    ends = _end_rows()
    curves, aucs = {}, {}
    for name in names:
        per_seed = {}
        for seed in range(1, 9):
            points = seed_curve(name, seed, metric, scale, budgets, grids, ends)
            if points:
                per_seed[seed] = points
        if per_seed:
            curves[name] = per_seed
            aucs[name] = {s: auc(p) for s, p in per_seed.items()}
    return curves, aucs


def sem(values):
    values = list(values)
    return st.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0


def main():
    from experiments import ALL

    results = {}
    for metric, scale, label in METRICS:
        curves, aucs = collect(metric, scale, ALL)
        results[metric] = (curves, aucs)
        print(
            f"\n=== AUC of {label} vs oracle calls, PMO construction "
            f"(carry-forward to {HORIZON:,}) ==="
        )
        print(f"{'exp':5s} {'n':>2s} {'AUC':>14s}   {'stop (evals)':>14s}")
        for name in ALL:
            if name not in aucs:
                continue
            values = list(aucs[name].values())
            stops = [curves[name][s][-1][0] for s in curves[name]]
            print(
                f"{name:5s} {len(values):2d} {st.mean(values):8.2f} ± {sem(values):4.2f}   "
                f"{st.mean(stops):8.0f} ± {sem(stops):4.0f}"
            )

    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.95))
    xs = np.unique(
        np.concatenate(
            [
                np.linspace(0, 2000, 120),
                np.logspace(np.log10(2000), np.log10(HORIZON), 60),
            ]
        )
    )

    for ax, (metric, scale, label) in zip(axes, METRICS):
        curves, _ = results[metric]
        for name in CURVE_EXPERIMENTS:
            if name not in curves:
                continue
            per_seed = curves[name]

            ys = np.array(
                [[value_at(per_seed[s], x) for s in sorted(per_seed)] for x in xs]
            )
            mean, err = ys.mean(axis=1), ys.std(axis=1, ddof=1) / np.sqrt(ys.shape[1])
            first_stop = min(per_seed[s][-1][0] for s in per_seed)
            solid = xs <= first_stop
            ax.plot(xs[solid], mean[solid], "-", lw=1.1, color=COLOR[name], label=name)
            ax.plot(xs[~solid], mean[~solid], ":", lw=0.9, color=COLOR[name])
            ax.fill_between(
                xs, mean - err, mean + err, color=COLOR[name], alpha=0.12, lw=0
            )
        ax.set_xscale("log")
        ax.set_xlim(100, HORIZON)
        ax.set_xlabel("unique oracle evaluations (log)")
        ax.set_ylabel(label)
        ax.grid(axis="y")
        ax.set_axisbelow(True)

        tikz_axes(ax)
        ax.legend(
            loc=LEGEND_LOC[metric], handlelength=1.4, borderpad=0.3, labelspacing=0.25
        )

    fig.tight_layout(w_pad=1.6)

    path = OUT / "fig_evaluation_auc.png"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    print(f"\nwrote {path}")

    dump = {"horizon": HORIZON, "grid": budgets_available(), "metrics": {}}
    for metric, scale, label in METRICS:
        curves, aucs = results[metric]
        dump["metrics"][metric] = {
            "label": label,
            "experiments": {
                name: {
                    "auc_mean": st.mean(aucs[name].values()),
                    "auc_sem": sem(aucs[name].values()),
                    "per_seed": {str(s): v for s, v in aucs[name].items()},
                    "stop_mean": st.mean(curves[name][s][-1][0] for s in curves[name]),
                }
                for name in aucs
            },
        }
    out = ROOT / "analysis" / "evaluation_auc.json"
    out.write_text(json.dumps(dump, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
