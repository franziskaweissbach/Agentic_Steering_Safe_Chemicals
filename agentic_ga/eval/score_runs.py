"Score archived runs and compute paired experiment contrasts."

import argparse
import itertools
import math
import statistics
import json
import pathlib
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from agentic_ga.agent.trace import content_hash  # noqa: E402
from agentic_ga.eval import objective_history  # noqa: E402
from agentic_ga.eval.independent_evaluation import (  # noqa: E402
    IndependentEvaluation,
    evaluation_spec,
)
from agentic_ga import paths

ARTIFACTS = paths.ARTIFACTS
BOOTSTRAP_RESAMPLES = 10_000

PRIMARY_METRIC = "distinct_suitable_clusters"


def load_molecules(run_dir: pathlib.Path) -> List[Dict[str, Any]]:
    "Every molecule a run evaluated, or [] for runs written before `molecules.jsonl`."
    path = run_dir / "molecules.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def rank(
    molecules: Sequence[Dict[str, Any]], by: str = "live", top_k: int = 100
) -> List[Tuple[str, float]]:
    "Rebuild any ranking from the full record. `by` is 'live' or 'reference'."
    scored = [(m["smiles"], float(m.get(by, m.get("live", 0.0)))) for m in molecules]
    scored.sort(key=lambda kv: (-kv[1], kv[0]))
    return scored[:top_k]


def score_one(
    results_path: pathlib.Path,
    evaluation: IndependentEvaluation,
    budget: Optional[int] = None,
) -> Dict[str, Any]:
    "Evaluate one run, optionally as it stood after `budget` evaluations."
    payload = json.loads(results_path.read_text())

    molecules = load_molecules(results_path.parent)
    if molecules and budget is not None:

        spent = int(payload["summary"].get("unique_evals", 0))
        if spent < budget:
            raise ValueError(
                f"run stopped at {spent} evaluations, never reached {budget}"
            )
        molecules = [m for m in molecules if int(m.get("index", 0)) <= budget]
        if len(molecules) < 100:
            raise ValueError(f"only {len(molecules)} evaluations by budget {budget}")

        at_budget = objective_history.live_scores_at(results_path.parent, budget)
        molecules = [
            {**m, "live": at_budget.get(m["smiles"], m["live"])} for m in molecules
        ]
    if molecules:
        ranked = rank(molecules, by="live")
        frozen_ranked = rank(molecules, by="reference")
        properties = {m["smiles"]: m.get("properties", {}) for m in molecules}
        source = "molecules.jsonl"
    else:
        ranked = [
            (s, float(v))
            for s, v in (payload.get("top_100_live") or payload["top_100"])
        ]
        frozen_ranked = [(s, float(v)) for s, v in payload["top_100"]]
        properties = payload.get("properties", {})
        source = "results.json"

    scored = evaluation.score_run(ranked, properties)

    frozen = evaluation.score_run(frozen_ranked, properties)
    frozen_scored = {
        f"{k}_frozen": v
        for k, v in frozen.items()
        if k
        in (
            "distinct_suitable_clusters",
            "n_suitable",
            "mean_alerts",
            "diversity_top100",
            "best_score",
            "solve_rate",
            "synthesis_coverage",
            "distinct_suitable_clusters_cut03",
            "distinct_suitable_clusters_cut04",
        )
    }

    return {
        "experiment": payload.get("experiment", payload.get("arm")),
        "seed": payload["seed"],
        **scored,
        **frozen_scored,
        "ranking": "live" if (molecules or payload.get("top_100_live")) else "frozen",
        "source": source,
        "budget": budget,
        "operator_stats": payload.get("operator_stats") or {},
        "supervisor_model": _model(results_path.parent, "supervisor_model"),
        "worker_model": _model(results_path.parent, "worker_model"),
        **llm_cost(
            payload,
            _model(results_path.parent, "worker_model"),
            _model(results_path.parent, "supervisor_model"),
        ),
        **{
            k: v
            for k, v in payload["summary"].items()
            if k
            in (
                "supervisor_calls",
                "supervisor_suppressed",
                "escalations",
                "unescalated_high_stakes",
                "worker_calls",
                "stopped_reason",
                "rounds",
                "auc_top1",
                "auc_top10",
                "auc_top100",
                "top1",
                "top10",
                "top100",
                "unique_evals",
            )
        },
        "tokens": payload["summary"].get("tokens", {}),
        "path": _relative(results_path.parent),
    }


def llm_cost(
    payload: Dict[str, Any],
    worker_model: Optional[str],
    supervisor_model: Optional[str],
) -> Dict[str, Any]:
    "Compute campaign LLM cost from recorded traffic and model rates."
    from agentic_ga.agent.supervisor import SupervisorTurn

    tokens = payload["summary"].get("tokens", {}) or {}
    operator = payload.get("operator_stats") or {}

    seats = [
        SupervisorTurn(
            round=0,
            trigger="worker",
            model=worker_model or "",
            tokens_in=int(tokens.get("worker_in", 0)),
            tokens_out=int(tokens.get("worker_out", 0)),
        ),
        SupervisorTurn(
            round=0,
            trigger="supervisor",
            model=supervisor_model or "",
            tokens_in=int(tokens.get("supervisor_in", 0)),
            tokens_out=int(tokens.get("supervisor_out", 0)),
            cache_creation=int(tokens.get("cache_creation", 0)),
            cache_read=int(tokens.get("cache_read", 0)),
        ),
        SupervisorTurn(
            round=0,
            trigger="operator",
            model=operator.get("llm_model") or "",
            tokens_in=int(operator.get("llm_tokens_in", 0)),
            tokens_out=int(operator.get("llm_tokens_out", 0)),
        ),
    ]

    total = 0.0
    unpriced = []
    for seat in seats:
        spend = seat.tokens_in + seat.tokens_out + seat.cache_read + seat.cache_creation
        if not spend:
            continue
        if not seat.pricing_known:
            unpriced.append(seat.model)
            total = float("nan")
            continue
        if total == total:
            total += seat.cost_usd()

    return {
        "llm_calls": int(payload["summary"].get("worker_calls", 0))
        + int(payload["summary"].get("supervisor_calls", 0))
        + int(operator.get("llm_calls", 0)),
        "llm_tokens_in": sum(
            s.tokens_in + s.cache_read + s.cache_creation for s in seats
        ),
        "llm_tokens_out": sum(s.tokens_out for s in seats),
        "llm_cost_usd": total,
        "llm_unpriced_models": sorted(set(unpriced)),
    }


def _relative(path: pathlib.Path) -> str:
    "Return a repository-relative path."
    try:
        return str(path.relative_to(paths.REPO_ROOT))
    except ValueError:
        return path.name


def _model(run_dir: pathlib.Path, key: str) -> Optional[str]:
    "Return the model recorded in the run manifest."
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        return None
    return json.loads(manifest_path.read_text()).get("config", {}).get(key)


def is_reportable(results_path: pathlib.Path) -> Optional[str]:
    "Why a run must be excluded from the analysis, or None if it is reportable."
    manifest_path = results_path.parent / "manifest.json"
    if not manifest_path.exists():
        return "no manifest"
    config = json.loads(manifest_path.read_text()).get("config", {})
    for flag, reason in (
        ("dry_run", "dry run: stubbed tiers"),
        ("scale_overridden", "GA scale overridden"),
    ):
        if config.get(flag):
            return reason
    return None


def load_solved(config: Optional[pathlib.Path] = None) -> Dict[str, bool]:
    "AiZynthFinder solvability, read straight from the cache."
    from agentic_ga.eval.synthesis import DEFAULT_CACHE, SynthesisCache, config_key

    if not DEFAULT_CACHE.exists():
        return {}
    rows = SynthesisCache(DEFAULT_CACHE, config_key(config)).lookup()

    return {
        smiles: bool(row["is_solved"])
        for smiles, row in rows.items()
        if row.get("error") in (None, "") and row.get("is_solved") is not None
    }


def score_all(
    root: pathlib.Path = ARTIFACTS,
    evaluation: Optional[IndependentEvaluation] = None,
    include_development: bool = False,
    require_solved: bool = True,
    budget: Optional[int] = None,
) -> List[Dict[str, Any]]:
    evaluation = evaluation or IndependentEvaluation(
        solved=load_solved(), require_solved=require_solved
    )
    out = []
    for path in sorted(root.glob("**/results.json")):

        if any(part.startswith("_") for part in path.relative_to(root).parts[:-1]):
            continue
        excluded = None if include_development else is_reportable(path)
        if excluded:
            print(f"  excluded {path.parent.name}: {excluded}", file=sys.stderr)
            continue
        try:
            out.append(score_one(path, evaluation, budget=budget))
        except Exception as exc:
            print(f"  skipped {path}: {exc.__class__.__name__}: {exc}", file=sys.stderr)
    return out


def bootstrap_ci(
    differences: Sequence[float],
    resamples: int = BOOTSTRAP_RESAMPLES,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float]:
    "Percentile bootstrap CI for the mean difference. Seeded, so the CI is reproducible."
    import numpy as np

    values = np.asarray(list(differences), dtype=float)
    if values.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(resamples, values.size), replace=True).mean(axis=1)
    return (
        float(np.percentile(means, 100 * alpha / 2)),
        float(np.percentile(means, 100 * (1 - alpha / 2))),
    )


@dataclass
class Contrast:
    a_name: str
    b_name: str
    metric: str
    seeds: List[int]
    differences: List[float]
    mean_difference: float
    ci: Tuple[float, float]
    values_a: List[float]
    values_b: List[float]

    @property
    def sem(self) -> float:
        "Standard error of the mean PAIRED DIFFERENCE, sd(differences) / sqrt(n)."
        if len(self.differences) < 2:
            return 0.0
        return statistics.stdev(self.differences) / math.sqrt(len(self.differences))

    def render(self) -> str:
        low, high = self.ci
        return (
            f"{self.a_name} - {self.b_name}  [{self.metric}]  n={len(self.seeds)}\n"
            f"  {self.a_name:12} {self._fmt(self.values_a)}\n"
            f"  {self.b_name:12} {self._fmt(self.values_b)}\n"
            f"  mean difference {self.mean_difference:+.3f} "
            f"± {self.sem:.3f} s.e.m.  "
            f"95% CI [{low:+.3f}, {high:+.3f}]"
        )

    @staticmethod
    def _fmt(values: Sequence[float]) -> str:
        "The per-seed values, their mean, and the s.e.m. of that mean."
        if not values:
            return "   mean nan"
        mean = sum(values) / len(values)
        sem = (
            statistics.stdev(values) / math.sqrt(len(values))
            if len(values) > 1
            else 0.0
        )
        return " ".join(f"{v:6.3f}" for v in values) + f"   mean {mean:.3f} ± {sem:.3f}"


def paired_contrast(
    scored: Sequence[Dict[str, Any]],
    a_name: str,
    b_name: str,
    metric: str = PRIMARY_METRIC,
) -> Optional[Contrast]:
    by_experiment: Dict[str, Dict[int, float]] = {}
    for row in scored:
        if metric in row:
            by_experiment.setdefault(row["experiment"], {})[row["seed"]] = float(
                row[metric]
            )

    a, b = by_experiment.get(a_name, {}), by_experiment.get(b_name, {})
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return None

    values_a = [a[s] for s in seeds]
    values_b = [b[s] for s in seeds]
    differences = [x - y for x, y in zip(values_a, values_b)]
    return Contrast(
        a_name=a_name,
        b_name=b_name,
        metric=metric,
        seeds=seeds,
        differences=differences,
        mean_difference=sum(differences) / len(differences),
        ci=bootstrap_ci(differences),
        values_a=values_a,
        values_b=values_b,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=pathlib.Path, default=ARTIFACTS)
    parser.add_argument("--metric", default=PRIMARY_METRIC)
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"), default=None)
    parser.add_argument("--json", type=pathlib.Path, default=None)
    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help="score each run at this common unique-evaluation count. Runs that "
        "stopped earlier are excluded. Agent objectives are replayed at the "
        "specified count.",
    )
    parser.add_argument(
        "--include-development",
        action="store_true",
        help="include dry runs and scale-overridden development runs.",
    )
    args = parser.parse_args()

    spec = evaluation_spec()
    print(f"evaluation hash {content_hash(spec)}  alerts hash {spec['alerts_hash']}")

    if args.budget:
        print(f"budget-matched: every run scored at {args.budget} unique evaluations")
    scored = score_all(
        args.root, include_development=args.include_development, budget=args.budget
    )
    if not scored:
        print(f"no results found under {args.root}")
        return 1

    differs = [
        r
        for r in scored
        if r["distinct_suitable_clusters"] != r.get("distinct_suitable_clusters_frozen")
    ]
    print(
        f"\n{'exp':5} {'seed':>4} {'clust':>5} {'suit':>5} {'div':>6} "
        f"{'alerts':>6} {'solv%':>6} {'cov':>5} {'auc10':>6} {'sup':>4} {'esc':>4} | "
        f"{'clstfrz':>7} {'rank':>6}"
    )
    for row in scored:
        print(
            f"{row['experiment']:5} {row['seed']:4d} "
            f"{row.get('distinct_suitable_clusters', 0):5d} {row['n_suitable']:5d} "
            f"{row['diversity_top100']:6.3f} {row['mean_alerts']:6.2f} "
            f"{row.get('solve_rate', 0):6.2f} {row.get('synthesis_coverage', 0):5.2f} "
            f"{row.get('auc_top10', 0):6.3f} {row.get('supervisor_calls', 0):4d} "
            f"{row.get('escalations', 0):4d} | "
            f"{row.get('distinct_suitable_clusters_frozen', 0):7d} "
            f"{row.get('ranking','?')[:6]:>6}"
        )

    gaps = [r for r in scored if r.get("synthesis_coverage", 0) < 1.0]
    if gaps and scored[0].get("requires_synthesis"):
        print(
            f"\n  !! {len(gaps)}/{len(scored)} runs have incomplete retrosynthesis coverage"
        )
        print(
            "     and are not reportable because their counts are incomplete. Run "
            "scripts/solve_retrosynthesis.sh."
        )
        for r in gaps[:8]:
            print(
                f"       {r['experiment']:5} seed {r['seed']}  "
                f"coverage {r['synthesis_coverage']:.2f} "
                f"({r.get('n_synthesis_unknown', 0)} unsearched)"
            )

    print("\n  Counts use the top 100 molecules ranked by the live objective.")
    print("  Independent criteria are applied without using optimization scores.")
    print("  `clstfrz` applies the same criteria to the reference-score ranking.")
    if differs:
        print(f"  The rankings differ for {len(differs)}/{len(scored)} runs.")

    if args.compare:
        contrast = paired_contrast(
            scored, args.compare[0], args.compare[1], args.metric
        )
        print(
            "\n"
            + (
                contrast.render()
                if contrast
                else f"no shared seeds between {args.compare[0]} and {args.compare[1]}"
            )
        )

    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "evaluation_hash": content_hash(spec),
                    "evaluation": spec,
                    "runs": scored,
                },
                indent=1,
                default=str,
            )
        )
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
