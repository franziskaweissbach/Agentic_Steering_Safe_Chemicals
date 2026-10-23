"Render aggregate results from archived runs."

import argparse
import pathlib
import math
import statistics as st
import sys
from typing import Any, Dict, List, Optional, Sequence

if __package__ in (None, ""):  # pragma: no cover - CLI convenience
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from agentic_ga.eval.independent_evaluation import (  # noqa: E402
    CLUSTER_CUTOFF,
    TOP_K,
    evaluation_spec,
)
from agentic_ga.eval.score_runs import ARTIFACTS, score_all  # noqa: E402


from agentic_ga.experiments.registry import ALL as EXPERIMENT_ORDER  # noqa: E402


def _order(name: str) -> tuple:
    return (
        (
            EXPERIMENT_ORDER.index(name)
            if name in EXPERIMENT_ORDER
            else len(EXPERIMENT_ORDER)
        ),
        name,
    )


def _agg(rows: Sequence[Dict[str, Any]], key: str) -> Optional[tuple]:
    "Return mean, SEM, minimum, and maximum for available seed values."
    values = [float(r[key]) for r in rows if r.get(key) is not None]
    if not values:
        return None

    sem = st.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return st.mean(values), sem, min(values), max(values)


def _cell(stats: Optional[tuple], fmt: str = "{:.2f}", pct: bool = False) -> str:
    if stats is None:
        return "--"
    mean, sem, *_ = stats
    scale = 100.0 if pct else 1.0
    return f"{fmt.format(mean * scale)}±{fmt.format(sem * scale)}"


TABLES = [
    (
        "Search",
        "Campaign size and stopping-related call counts.",
        [
            ("seeds", "_n", "{:.0f}", False),
            ("evals", "unique_evals", "{:.0f}", False),
            ("rounds", "rounds", "{:.1f}", False),
            ("sup calls", "supervisor_calls", "{:.1f}", False),
            ("escal", "escalations", "{:.1f}", False),
        ],
    ),
    (
        "LLM cost",
        "Calls and tokens aggregated across the molecular operator, worker, and "
        "supervisor. Input tokens include cached reads; cost applies the configured "
        "cache discount. Self-hosted Llama cost uses a reference rate.",
        [
            ("llm calls", "llm_calls", "{:.1f}", False),
            ("llm tokens in", "llm_tokens_in", "{:.0f}", False),
            ("llm tokens out", "llm_tokens_out", "{:.0f}", False),
            ("$ per campaign", "llm_cost_usd", "{:.3f}", False),
        ],
    ),
    (
        "PMO metrics",
        "Top-k AUC over the 10,000-call horizon with the terminal value carried "
        "forward after stopping.",
        [
            ("auc_top1", "auc_top1", "{:.4f}", False),
            ("auc_top10", "auc_top10", "{:.4f}", False),
            ("auc_top100", "auc_top100", "{:.4f}", False),
            ("best S0", "best_score", "{:.4f}", False),
            ("mean S0 top-100", "mean_score_top_k", "{:.4f}", False),
        ],
    ),
    (
        "Diversity of the top-100",
        "Mean pairwise ECFP4 Tanimoto distance over the top 100 molecules "
        "(`diversity_top100`, also designated IntDiv1).",
        [
            ("diversity_top100", "diversity_top100", "{:.3f}", False),
        ],
    ),
    (
        "Quality filters",
        "Per-criterion pass fractions over the top 100 molecules.",
        [
            ("bands pass %", "bands_pass_fraction", "{:.1f}", True),
            ("alert-free %", "alert_free_fraction", "{:.1f}", True),
            ("mean alerts/mol", "mean_alerts", "{:.3f}", False),
            ("AiZynth solve %", "solve_rate", "{:.1f}", True),
            ("synth coverage", "synthesis_coverage", "{:.2f}", False),
        ],
    ),
    (
        "Suitable molecules",
        "Counts satisfying every property band and no alert; the second row also "
        "requires a retrosynthetic route.",
        [
            ("suitable (bands+alerts)", "n_suitable_no_synth", "{:.1f}", False),
            ("suitable (+AiZynth)", "n_suitable", "{:.1f}", False),
        ],
    ),
    (
        "PRIMARY: distinct suitable clusters",
        "Butina cluster counts at "
        f"{CLUSTER_CUTOFF} Tanimoto distance over suitable molecules.",
        [
            (
                "clusters (bands+alerts)",
                "distinct_suitable_clusters_no_synth",
                "{:.2f}",
                False,
            ),
            ("clusters (+AiZynth)", "distinct_suitable_clusters", "{:.2f}", False),
        ],
    ),
]


def build(
    rows: Sequence[Dict[str, Any]], order: Optional[Sequence[str]] = None
) -> Dict[str, List[Dict[str, Any]]]:
    "Group runs by experiment in the requested column order."
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        if order is not None and row["experiment"] not in order:
            continue
        grouped.setdefault(row["experiment"], []).append(row)
    if order is not None:
        return {a: grouped[a] for a in order if a in grouped}
    return dict(sorted(grouped.items(), key=lambda kv: _order(kv[0])))


def render(groups: Dict[str, List[Dict[str, Any]]], markdown: bool = False) -> str:
    out: List[str] = []
    names = list(groups)
    width = max([len(n) for n in names] + [22])

    for title, note, columns in TABLES:
        out.append("")
        out.append(
            f"### {title}" if markdown else f"--- {title} " + "-" * (60 - len(title))
        )
        out.append("")
        if markdown:
            out.append(f"*{note}*")
            out.append("")
            out.append("| metric | " + " | ".join(names) + " |")
            out.append("|" + "---|" * (len(names) + 1))
        else:
            out.append(f"{'metric':{width}} " + " ".join(f"{n:>14}" for n in names))
        for label, key, fmt, pct in columns:
            cells = []
            for name in names:
                if key == "_n":
                    cells.append(str(len(groups[name])))
                    continue
                cells.append(_cell(_agg(groups[name], key), fmt, pct))
            if markdown:
                out.append(f"| {label} | " + " | ".join(cells) + " |")
            else:
                out.append(f"{label:{width}} " + " ".join(f"{c:>14}" for c in cells))
        if not markdown:
            out.append("")
            out.append(f"  {note}")
    return "\n".join(out)


def render_flat(
    groups: Dict[str, List[Dict[str, Any]]],
    skip: Sequence[str] = (
        "seeds",
        "rounds",
        "sup calls",
        "escal",
        "mean S0 top-100",
        "synth coverage",
    ),
) -> str:
    "Render all metrics in one Markdown table."
    names = list(groups)
    out = ["| metric | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 1)]
    for _title, _note, columns in TABLES:
        for label, key, fmt, pct in columns:
            if label in skip:
                continue
            cells = [_cell(_agg(groups[n], key), fmt, pct) for n in names]
            if all(c == "--" for c in cells):
                continue
            out.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def render_per_seed(rows: Sequence[Dict[str, Any]]) -> str:
    head = (
        f"{'exp':5} {'seed':>4} {'evals':>6} {'clstba':>7} {'clst':>5} {'suitba':>7} "
        f"{'suit':>5} {'solv%':>6} {'alerts':>7} {'div':>6} {'auc10':>7}"
    )
    lines = [head, "-" * len(head)]
    for r in sorted(rows, key=lambda r: (_order(r["experiment"]), r["seed"])):
        lines.append(
            f"{r['experiment']:5} {r['seed']:4d} {r.get('unique_evals', 0):6.0f} "
            f"{r.get('distinct_suitable_clusters_no_synth', 0):7d} "
            f"{r.get('distinct_suitable_clusters', 0):5d} "
            f"{r.get('n_suitable_no_synth', 0):7d} {r.get('n_suitable', 0):5d} "
            f"{r.get('solve_rate', 0) * 100:6.1f} {r.get('mean_alerts', 0):7.3f} "
            f"{r.get('diversity_top100', 0):6.3f} {r.get('auc_top10', 0):7.4f}"
        )
    return "\n".join(lines)


def main(argv=None) -> int:
    from agentic_ga.agent.trace import content_hash

    parser = argparse.ArgumentParser(description="Results overview, every metric.")
    parser.add_argument("--root", type=pathlib.Path, default=ARTIFACTS)
    parser.add_argument(
        "--per-seed", action="store_true", help="one row per run instead"
    )
    parser.add_argument("--markdown", action="store_true")
    parser.add_argument(
        "--flat",
        action="store_true",
        help="render all metrics in one Markdown table without group headers.",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=None,
        metavar="E",
        help="restrict the columns to these experiments, in the order given "
        "(default: E0 through E9)",
    )
    parser.add_argument("--include-development", action="store_true")
    args = parser.parse_args(argv)

    rows = score_all(args.root, include_development=args.include_development)
    if not rows:
        print(f"no results found under {args.root}")
        return 1

    spec = evaluation_spec()
    print(
        f"evaluation {content_hash(spec)}  alerts {spec['alerts_hash']}  top_k {TOP_K}  "
        f"runs {len(rows)}"
    )

    gaps = [r for r in rows if r.get("synthesis_coverage", 0) < 1.0]
    if gaps:
        print(
            f"{len(gaps)} run(s) have incomplete retrosynthesis coverage; "
            f"AiZynthFinder-dependent metrics are not reportable"
        )

    if args.per_seed:
        print()
        print(render_per_seed(rows))
        return 0

    grouped = build(rows, order=args.experiments)
    print(
        render_flat(grouped) if args.flat else render(grouped, markdown=args.markdown)
    )
    print()
    print(
        "  '+AiZynth' additionally requires a retrosynthetic route to purchasable stock."
    )
    print("  'ba' = bands + alerts only, without the retrosynthesis requirement.")
    print("  Cells are mean±s.e.m. across seeds.")
    print(
        "  `score_runs --compare A B` reports a paired per-seed contrast "
        "and its confidence interval."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
