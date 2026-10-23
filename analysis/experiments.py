"Shared experiment names, data loading, and figure style."

import json
import pathlib

import matplotlib as mpl

ROOT = pathlib.Path(__file__).resolve().parent.parent
SNAPSHOT = ROOT / "artifacts" / "evaluation.json"
ARTIFACTS = ROOT / "artifacts"
OUT = ROOT / "analysis" / "figures"
OUT.mkdir(exist_ok=True)


INK = "#0b0b0b"
GRID = "#e4e3df"


E_COLOUR = {
    "E0": "#0957aa",
    "E1": "#108ca0",
    "E2": "#7d9a6a",
    "E3": "#3d3d3d",
    "E4": "#c04b62",
    "E5": "#9080e7",
}

E_MARKER = {"E0": "o", "E1": "s", "E2": "^", "E3": "D", "E4": "v", "E5": "P"}

RC = {
    "figure.dpi": 200,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["cmr10", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7.5,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.7,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "legend.handletextpad": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
}
mpl.rcParams.update(RC)


MAIN = ["E0", "E1", "E2", "E3", "E4", "E5"]
ALL = MAIN + ["E6", "E7", "E8", "E9"]


LABEL = {
    "E0": "E0  plain GA (PMO 120/70)",
    "E1": "E1  diversity-aware selection",
    "E2": "E2  alert hard-filter",
    "E3": "E3  batched MOLLEO-style crossover",
    "E4": "E4  two-tier agent",
    "E5": "E5  agent, objective frozen",
    "E6": "E6  worker tier only",
    "E7": "E7  supervisor tier only",
    "E8": "E8  llama supervisor, two tiers",
    "E9": "E9  llama supervisor, fused, every round",
}


def load():
    "`(all rows, {experiment: rows sorted by seed})` from the frozen snapshot."
    runs = json.loads(SNAPSHOT.read_text())["runs"]
    by_e = {}
    for r in runs:
        by_e.setdefault(r["experiment"], []).append(r)
    for v in by_e.values():
        v.sort(key=lambda r: r["seed"])
    return runs, by_e


def tikz_axes(ax, x_arrow=True, y_arrow=True):
    "Draw the axes as arrows instead of matplotlib spines."
    for spine in ax.spines.values():
        spine.set_visible(False)
    head = dict(
        arrowstyle="-|>,head_width=0.13,head_length=0.32",
        color=INK,
        linewidth=0.7,
        shrinkA=0,
        shrinkB=0,
    )
    line = dict(
        transform=ax.transAxes,
        color=INK,
        lw=0.7,
        clip_on=False,
        solid_capstyle="butt",
        zorder=6,
    )
    for on, tip in ((x_arrow, (1.045, 0.0)), (y_arrow, (0.0, 1.07))):
        end = (1.0, 0.0) if tip[1] == 0.0 else (0.0, 1.0)
        if on:
            ax.annotate(
                "",
                xy=tip,
                xytext=(0, 0),
                xycoords=ax.transAxes,
                textcoords=ax.transAxes,
                arrowprops=head,
                annotation_clip=False,
                zorder=6,
            )

            ax.annotate(
                ".",
                xy=(tip[0] + 0.012, tip[1] + 0.02),
                alpha=0.0,
                xycoords=ax.transAxes,
                annotation_clip=False,
                ha="left",
                va="bottom",
                fontsize=7,
            )
        else:
            ax.plot([0, end[0]], [0, end[1]], **line)
