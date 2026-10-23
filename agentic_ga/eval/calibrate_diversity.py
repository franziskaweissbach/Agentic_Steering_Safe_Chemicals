"Calibrate diversity triggers against non-agentic runs."

import argparse
import json
import pathlib
import statistics as st
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence

if __package__ in (None, ""):  # pragma: no cover - CLI convenience
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from agentic_ga.agent.trace import content_hash, git_commit  # noqa: E402
from agentic_ga import paths

ARTIFACTS = paths.ARTIFACTS


CORPUS_DIR = ARTIFACTS / "_calibration"
OUTPUT = ARTIFACTS / "calibration" / "diversity_trigger.json"


NULL_EXPERIMENTS = ("E0", "E1")
NULL_SEEDS = (1, 2, 3, 4, 5, 6, 7, 8)


TARGET_FIRING_RATE = 0.25
TOLERANCE = 0.03


PERCENTILE_GRID = tuple(p / 200 for p in range(1, 100))


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def run_null_corpus(python: str = sys.executable, force: bool = False) -> None:
    "Run the non-agent arms into `_calibration/`."
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    for name in NULL_EXPERIMENTS:
        for seed in NULL_SEEDS:
            out = CORPUS_DIR / name / f"seed{seed:02d}"
            if (out / "results.json").exists() and not force:
                print(f"  {name} seed {seed}: present, skipping")
                continue
            print(f"  {arm} seed {seed}: running")
            subprocess.run(
                [
                    python,
                    "-m",
                    "agentic_ga.experiments.run",
                    "--experiment",
                    name,
                    "--seed",
                    str(seed),
                    "--patience",
                    "10",
                    "--out",
                    str(out),
                ],
                cwd=str(pathlib.Path(__file__).resolve().parents[2]),
                check=True,
                stdout=subprocess.DEVNULL,
            )


def load_rounds(root: pathlib.Path = CORPUS_DIR) -> List[Dict[str, Any]]:
    "Per-round cluster statistics from every null run, with the previous round's entropy"
    rows: List[Dict[str, Any]] = []
    for results in sorted(root.glob("*/seed*/results.json")):
        payload = json.loads(results.read_text())
        previous: Optional[float] = None
        for record in payload.get("rounds", []):
            if not record.get("n_clusters"):
                continue
            rows.append(
                {
                    "experiment": payload.get("experiment", payload.get("arm")),
                    "seed": payload["seed"],
                    "round": record["round"],
                    "evenness": record["cluster_evenness"],
                    "cluster_entropy": record["cluster_entropy"],
                    "largest_share": record["largest_cluster_share"],
                    "n_clusters": record["n_clusters"],
                    "drop": (
                        (previous - record["cluster_entropy"])
                        if previous is not None
                        else None
                    ),
                    "murcko_entropy": record.get("entropy"),
                }
            )
            previous = record["cluster_entropy"]
    return rows


def firing_rate(
    rows: Sequence[Dict[str, Any]],
    cluster_evenness_floor: float,
    cluster_entropy_drop: float,
    largest_cluster_ceiling: float,
) -> float:
    "Fraction of null rounds the trigger would fire on."
    if not rows:
        return 0.0
    fired = 0
    for row in rows:
        if (
            row["evenness"] < cluster_evenness_floor
            or row["largest_share"] > largest_cluster_ceiling
            or (row["drop"] is not None and row["drop"] > cluster_entropy_drop)
        ):
            fired += 1
    return fired / len(rows)


def thresholds_at(
    rows: Sequence[Dict[str, Any]], strictness: float
) -> Dict[str, float]:
    "All three thresholds read off the null at one strictness percentile."
    drops = [r["drop"] for r in rows if r["drop"] is not None]
    return {
        "cluster_evenness_floor": _percentile(
            [r["evenness"] for r in rows], strictness
        ),
        "cluster_entropy_drop": _percentile(drops, 1.0 - strictness) if drops else 1.0,
        "largest_cluster_ceiling": _percentile(
            [r["largest_share"] for r in rows], 1.0 - strictness
        ),
    }


def solve(
    rows: Sequence[Dict[str, Any]], target: float = TARGET_FIRING_RATE
) -> Dict[str, Any]:
    "Walk the strictness grid and keep the setting whose realised rate is closest to target."
    trace: List[Dict[str, Any]] = []
    for strictness in PERCENTILE_GRID:
        thresholds = thresholds_at(rows, strictness)
        rate = firing_rate(rows, **thresholds)
        trace.append({"strictness": strictness, **thresholds, "realised_rate": rate})

    best = min(
        trace,
        key=lambda step: (abs(step["realised_rate"] - target), step["strictness"]),
    )
    return {
        "target_firing_rate": target,
        "tolerance": TOLERANCE,
        "chosen": {
            k: best[k]
            for k in (
                "cluster_evenness_floor",
                "cluster_entropy_drop",
                "largest_cluster_ceiling",
            )
        },
        "chosen_strictness": best["strictness"],
        "realised_rate": best["realised_rate"],
        "within_tolerance": abs(best["realised_rate"] - target) <= TOLERANCE,
        "search": trace,
    }


def report(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    "The null distribution, plus what the retired Murcko rule did on the same rounds."
    evenness = [r["evenness"] for r in rows]
    drops = [r["drop"] for r in rows if r["drop"] is not None]
    largest = [r["largest_share"] for r in rows]
    murcko = [r["murcko_entropy"] for r in rows if r["murcko_entropy"] is not None]
    return {
        "n_rounds": len(rows),
        "n_runs": len({(r["experiment"], r["seed"]) for r in rows}),
        "experiments": sorted({r["experiment"] for r in rows}),
        "evenness": {
            "p05": _percentile(evenness, 0.05),
            "median": st.median(evenness),
            "min": min(evenness),
            "max": max(evenness),
        },
        "cluster_entropy_drop": (
            {
                "p95": _percentile(drops, 0.95),
                "median": st.median(drops),
                "max": max(drops),
            }
            if drops
            else {}
        ),
        "largest_share": {
            "p99": _percentile(largest, 0.99),
            "median": st.median(largest),
            "max": max(largest),
        },
        "retired_murcko_floor_would_fire": (
            sum(1 for m in murcko if m < 1.0) / len(murcko) if murcko else None
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true", help="run the null corpus first")
    parser.add_argument(
        "--force", action="store_true", help="re-run runs already present"
    )
    parser.add_argument("--root", type=pathlib.Path, default=CORPUS_DIR)
    args = parser.parse_args(argv)

    if args.run:
        print(f"null corpus -> {args.root}")
        run_null_corpus(force=args.force)

    rows = load_rounds(args.root)
    if not rows:
        print(f"no cluster-bearing rounds under {args.root}; run with --run first")
        return 1

    distribution = report(rows)
    solution = solve(rows)
    payload = {
        "corpus": {
            "root": str(args.root),
            "arms": NULL_EXPERIMENTS,
            "seeds": list(NULL_SEEDS),
            "contains_agent_experiment": False,
            "runs": sorted(
                f"{r['experiment']}/seed{r['seed']:02d}"
                for r in {(x["experiment"], x["seed"]): x for x in rows}.values()
            ),
        },
        "distribution": distribution,
        **solution,
        "git": git_commit(),
    }
    payload["content_hash"] = content_hash(
        {k: v for k, v in payload.items() if k != "search"}
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=1, default=str))

    print(
        f"\nnull corpus: {distribution['n_rounds']} rounds over {distribution['n_runs']} runs "
        f"({', '.join(distribution['experiments'])}), no agent experiment"
    )
    print(
        f"  evenness      p05 {distribution['evenness']['p05']:.3f}  "
        f"median {distribution['evenness']['median']:.3f}"
    )
    print(
        f"  largest share p99 {distribution['largest_share']['p99']:.3f}  "
        f"median {distribution['largest_share']['median']:.3f}"
    )
    if distribution["cluster_entropy_drop"]:
        print(f"  entropy drop  p95 {distribution['cluster_entropy_drop']['p95']:.3f}")
    if distribution["retired_murcko_floor_would_fire"] is not None:
        print(
            f"\n  retired Murcko floor (H < 1.0) would fire on "
            f"{distribution['retired_murcko_floor_would_fire']:.0%} of these rounds"
        )
    print(
        f"\ntarget firing rate {TARGET_FIRING_RATE:.0%} -> realised "
        f"{solution['realised_rate']:.0%}"
        f"{'' if solution['within_tolerance'] else '  ** OUTSIDE TOLERANCE **'}"
    )
    for key, value in solution["chosen"].items():
        print(f"  {key:26} {value:.4f}")
    print(f"\nwritten to {OUTPUT}  (hash {payload['content_hash']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
