"Generate paper Figure 2 from archived results."

import collections
import json
import pathlib

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from scipy import stats


from experiments import (  # noqa: F401  (GRID reaches the figure via rcParams)
    ARTIFACTS,
    E_COLOUR,
    GRID,
    INK,
    OUT,
    SNAPSHOT,
    tikz_axes,
)

SEQ = ["#87b7f6", "#3273c8", "#0a2947"]


NEUTRAL = "#d8d7d2"


PANEL_ASPECT = 0.78
WIDTH_RATIO = 1.45

ES = ["E0", "E1", "E2", "E3", "E4", "E5"]


def load():
    snapshot = json.loads(SNAPSHOT.read_text())
    by_e = collections.defaultdict(list)
    for r in snapshot["runs"]:
        if r["experiment"] in ES:
            by_e[r["experiment"]].append(r)
    for v in by_e.values():
        v.sort(key=lambda r: r["seed"])
    missing = [e for e in ES if len(by_e[e]) != 8]
    if missing:
        raise SystemExit(f"expected 8 seeds per experiment; short: {missing}")
    return by_e, snapshot["evaluation"]


def phenol_oh_per_run(e, seed, top_k=100):
    "Mean aromatic hydroxyls per molecule in a run's live top-100."
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    patt = Chem.MolFromSmarts("[OX2H]-c")
    path = ARTIFACTS / e / f"seed{seed:02d}" / "molecules.jsonl"
    mols = [json.loads(line) for line in path.read_text().splitlines()]
    mols.sort(key=lambda m: (-m["live"], m["index"]))
    counts = [
        len(mol.GetSubstructMatches(patt))
        for mol in (Chem.MolFromSmiles(m["smiles"]) for m in mols[:top_k])
        if mol is not None
    ]
    return float(np.mean(counts))


def main():
    by_e, evaluation = load()
    fig, (ax, ax2) = plt.subplots(
        1,
        2,
        figsize=(5.5, 2.15),
        gridspec_kw={"width_ratios": [WIDTH_RATIO, 1], "wspace": 0.42},
    )

    es = list(reversed(ES))
    y = np.arange(len(es))
    bands = [100 * np.mean([r["bands_pass_fraction"] for r in by_e[e]]) for e in es]
    both = [np.mean([r["n_suitable_no_synth"] for r in by_e[e]]) for e in es]
    solved = [np.mean([r["n_suitable"] for r in by_e[e]]) for e in es]
    per_seed_solved = [[r["n_suitable"] for r in by_e[e]] for e in es]

    h = 0.46

    for values, colour, label in (
        (np.full(len(es), 100.0), NEUTRAL, "properties unsuitable"),
        (bands, SEQ[0], "suitable properties, not alert-free, no route"),
        (both, SEQ[1], "suitable properties, alert-free, no route"),
        (solved, SEQ[2], "suitable properties, alert-free, route found"),
    ):
        ax.barh(y, values, height=h, color=colour, label=label, zorder=3)
    for yi, v in zip(y, solved):

        ax.text(
            9.0,
            yi,
            f"{v:.0f}",
            va="center_baseline",
            ha="right",
            fontsize=5.8,
            color="white",
            zorder=5,
        )
    ax.set_yticks(y, es)

    ax.set_ylim(-0.6, len(es) - 0.4)
    ax.set_xlim(0, 104)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("top-100 generated molecules")
    ax.xaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)

    ax.set_box_aspect(PANEL_ASPECT / WIDTH_RATIO)
    tikz_axes(ax, x_arrow=True, y_arrow=False)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.28),
        ncols=1,
        handlelength=1.0,
        handleheight=0.9,
        labelspacing=0.28,
        borderpad=0.0,
    )

    per_e = {
        e: (
            [phenol_oh_per_run(e, r["seed"]) for r in by_e[e]],
            [100 * r["solve_rate"] for r in by_e[e]],
        )
        for e in ES
    }
    xs = [v for e in ES for v in per_e[e][0]]
    ys = [v for e in ES for v in per_e[e][1]]

    fit = np.polyfit(xs, ys, 1)
    grid = np.linspace(min(xs), max(xs), 50)
    ax2.plot(
        grid, np.polyval(fit, grid), color=INK, lw=0.9, ls=(0, (3.5, 2.5)), zorder=2
    )

    for e in ES:
        ex, ey = per_e[e]
        ax2.scatter(
            ex,
            ey,
            s=11,
            marker="o",
            color=E_COLOUR[e],
            alpha=0.9,
            linewidths=0,
            label=e,
            zorder=3,
        )

    rho = float(stats.spearmanr(xs, ys).statistic)
    pearson_r = float(np.corrcoef(xs, ys)[0, 1])
    ax2.annotate(
        rf"$\rho = {rho:.2f}$",
        xy=(0.97, 0.95),
        xycoords="axes fraction",
        ha="right",
        va="top",
        fontsize=7,
        color=INK,
    )
    ax2.set_xlabel("mean aromatic -OH in top-100")

    ax2.set_ylabel("AiZynthFinder\nsolve rate (%)")

    ax2.set_xlim(1.0, 6.0)
    ax2.set_ylim(0, 70)
    ax2.set_xticks([1, 2, 3, 4, 5, 6])
    ax2.xaxis.set_minor_locator(mticker.MultipleLocator(0.5))
    ax2.set_yticks(range(0, 71, 10))
    ax2.set_box_aspect(PANEL_ASPECT)
    ax2.tick_params(axis="x", which="minor", length=1.5)
    tikz_axes(ax2, x_arrow=True, y_arrow=True)

    handles, labels = ax2.get_legend_handles_labels()
    order = [0, 3, 1, 4, 2, 5]
    ax2.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="upper center",
        bbox_to_anchor=(0.48, -0.30),
        ncols=3,
        handlelength=0.9,
        columnspacing=0.9,
        labelspacing=0.28,
        handletextpad=0.35,
        borderpad=0.0,
    )

    fig.savefig(OUT / "fig_results.pdf", pad_inches=0.06)
    fig.savefig(OUT / "fig_results.png", pad_inches=0.06)
    plt.close(fig)
    print(f"alerts {evaluation['alerts_hash']}  evaluation top_k {evaluation['top_k']}")
    print("route counts, mean [min, max] over 8 seeds:")
    for e, m, seeds in zip(es, solved, per_seed_solved):
        print(f"  {e}  {m:5.1f}  [{min(seeds):.0f}, {max(seeds):.0f}]")
    print(
        f"Spearman rho = {rho:.3f}  (Pearson r = {pearson_r:.3f})  over n = {len(xs)} runs"
    )
    print("wrote", OUT / "fig_results.pdf")


if __name__ == "__main__":
    main()
