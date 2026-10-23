"Generate paper Tables 2 and 8 from archived evaluations."

import collections
import json
import math
import pathlib
import statistics as st

from experiments import ALL, MAIN, SNAPSHOT
from figure_evaluation_auc import collect

OUT_DIR = pathlib.Path(__file__).resolve().parent / "tables"
OUT_DIR.mkdir(exist_ok=True)

HEADLINE = {"E4"}
MAIN_GROUPS = [
    (
        "Search",
        [
            ("Unique evaluations", "unique_evals", "{:.0f}", 1.0, False),
        ],
    ),
    (
        r"Optimization-score metrics$^{\dagger}$",
        [
            (r"AUC top-100$\uparrow$", "auc_top100", "{:.3f}", 1.0, True),
            (r"Best $S_0$$\uparrow$", "best_score", "{:.3f}", 1.0, True),
        ],
    ),
    (
        "Independent evaluation at stopping",
        [
            (
                r"Properties in range (\%)$\uparrow$",
                "bands_pass_fraction",
                "{:.1f}",
                100.0,
                True,
            ),
            (
                r"Alert-free (\%)$\uparrow$",
                "alert_free_fraction",
                "{:.1f}",
                100.0,
                True,
            ),
            (
                r"AiZynthFinder solved (\%)$\uparrow$",
                "solve_rate",
                "{:.1f}",
                100.0,
                True,
            ),
            (
                r"Suitable molecules$^{\ddagger}\uparrow$",
                "n_suitable",
                "{:.1f}",
                1.0,
                True,
            ),
            (
                r"Distinct suitable clusters$\uparrow$",
                "distinct_suitable_clusters",
                "{:.1f}",
                1.0,
                True,
            ),
        ],
    ),
    (
        "Area under the independent-evaluation curve vs. unique oracle calls",
        [
            (
                r"AUC suitable molecules$\uparrow$",
                "evaluation_auc_n_suitable",
                "{:.1f}",
                1.0,
                True,
            ),
            (
                r"AUC distinct suitable clusters$\uparrow$",
                "evaluation_auc_distinct_suitable_clusters",
                "{:.1f}",
                1.0,
                True,
            ),
        ],
    ),
]

FULL_GROUPS = [
    ("Search", MAIN_GROUPS[0][1]),
    (
        r"Optimization-score metrics$^{\dagger}$",
        [
            (r"AUC top-1$\uparrow$", "auc_top1", "{:.4f}", 1.0, True),
            (r"AUC top-10$\uparrow$", "auc_top10", "{:.4f}", 1.0, True),
            (r"AUC top-100$\uparrow$", "auc_top100", "{:.4f}", 1.0, True),
            (r"Best $S_0$$\uparrow$", "best_score", "{:.4f}", 1.0, True),
        ],
    ),
    ("Independent evaluation at stopping", MAIN_GROUPS[2][1]),
    (
        "Area under the independent-evaluation curve vs. unique oracle calls",
        [
            (
                r"AUC AiZynthFinder solved (\%)$\uparrow$",
                "evaluation_auc_solve_rate",
                "{:.1f}",
                1.0,
                True,
            ),
            *MAIN_GROUPS[3][1],
        ],
    ),
]


def load_by_experiment():
    by_experiment = collections.defaultdict(list)
    for row in json.loads(SNAPSHOT.read_text())["runs"]:
        by_experiment[row["experiment"]].append(row)

    for metric, scale in (
        ("solve_rate", 100.0),
        ("n_suitable", 1.0),
        ("distinct_suitable_clusters", 1.0),
    ):
        _, aucs = collect(metric, scale, ALL)
        key = f"evaluation_auc_{metric}"
        for experiment, per_seed in aucs.items():
            rows = {row["seed"]: row for row in by_experiment[experiment]}
            for seed, value in per_seed.items():
                rows[seed][key] = value
    return by_experiment


def aggregate(rows, key, scale):
    values = [float(row[key]) * scale for row in rows]
    sem = st.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return st.mean(values), sem


def format_number(value, fmt):
    text = fmt.format(value)
    return text[1:] if text.startswith("0.") else text


def render(by_experiment, experiments, groups, caption, label, note, filename):
    names = [name for name in experiments if name in by_experiment]
    header = " & ".join(
        (rf"\textbf{{{name}}}" if name in HEADLINE else name) for name in names
    )

    body = []
    for group, metrics in groups:
        body.append(r"\addlinespace[2pt]")
        body.append(
            rf"\multicolumn{{{len(names) + 1}}}{{@{{}}l}}{{\emph{{{group}}}}} \\"
        )
        for metric_label, key, fmt, scale, bold_best in metrics:
            values = {
                name: aggregate(by_experiment[name], key, scale) for name in names
            }
            best = max(value[0] for value in values.values()) if bold_best else None
            cells = []
            for name in names:
                mean, sem = values[name]
                cell = (
                    f"{format_number(mean, fmt)}"
                    + r"\,$\pm$\,"
                    + f"{format_number(sem, fmt)}"
                )
                if best is not None and mean == best:
                    cell = rf"\textbf{{{cell}}}"
                cells.append(cell)
            body.append(f"{metric_label} & " + " & ".join(cells) + r" \\")

    text = TEMPLATE.format(
        caption=caption,
        label=label,
        columns="l" + "r" * len(names),
        header=header,
        body="\n".join(body),
        note=note,
    )
    output = OUT_DIR / filename
    output.write_text(text)
    print("wrote", output.relative_to(pathlib.Path(__file__).resolve().parents[1]))


def main():
    by_experiment = load_by_experiment()
    render(
        by_experiment,
        MAIN,
        MAIN_GROUPS,
        r"Evaluation across eight random seeds (mean$\pm$s.e.m.); bold denotes best mean.",
        "tab:results",
        (
            r"$^\dagger$E4 follows its revised live objective, so its optimization-score metrics "
            r"are not directly comparable with the fixed-objective experiments. "
            r"$^\ddagger$Suitability requires every property band, no structural alert, and an "
            r"AiZynthFinder route."
        ),
        "table_results.tex",
    )
    render(
        by_experiment,
        ALL,
        FULL_GROUPS,
        r"Full results. Mean$\pm$standard error over eight random seeds; bold marks the row maximum.",
        "tab:full-results",
        (
            r"E4 and E7--E9 follow revised live objectives, so their optimization-score metrics "
            r"are not directly comparable with fixed-objective experiments. Suitability requires "
            r"every property band, no structural alert, and an AiZynthFinder route."
        ),
        "table_full_results.tex",
    )


TEMPLATE = r"""% Generated by analysis/table_results.py.
% Requires \usepackage{{booktabs}}.
\begin{{table}}[t]
\centering
\caption{{{caption}}}
\label{{{label}}}
\scriptsize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{@{{}}{columns}@{{}}}}
\toprule
& {header} \\
\midrule
{body}
\bottomrule
\end{{tabular}}

\vspace{{2pt}}
\parbox{{\linewidth}}{{\scriptsize {note}}}
\end{{table}}
"""


if __name__ == "__main__":
    main()
