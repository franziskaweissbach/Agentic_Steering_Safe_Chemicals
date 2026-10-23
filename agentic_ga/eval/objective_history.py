"Replay objective changes recorded in campaign traces."

import copy
import json
import pathlib
from typing import Any, Dict, List, Optional, Sequence, Tuple
from agentic_ga import paths

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))


ACTION_CONFIG = "agent:update_scoring_config"


def apply_patch(config: Dict[str, Any], payload: Dict[str, Any]) -> Dict[str, Any]:
    "Fold one logged `update_scoring_config` payload into `config`, returning a new dict."
    out = copy.deepcopy(config)

    weights = payload.get("weights") or {}
    if weights:
        for component in out.get("manual_scoring_components", []):
            if component["prop"] in weights:
                component["weight"] = float(weights[component["prop"]])

    scale_spec = payload.get("scale_spec") or {}
    if scale_spec:
        from agentic_ga.oracle.properties import DEFAULT_SCALE_SPEC

        spec = out.setdefault(
            "scale_spec", {k: dict(v) for k, v in DEFAULT_SCALE_SPEC.items()}
        )
        for prop, shape in scale_spec.items():
            if prop in spec:
                spec[prop] = {**spec[prop], **shape}

    if payload.get("wanted"):
        out["wanted_substructures"] = list(payload["wanted"])
    if payload.get("unwanted"):
        out["unwanted_substructures"] = list(payload["unwanted"])
    return out


def _round_evals(results: Dict[str, Any]) -> Dict[int, int]:
    "Round index -> cumulative unique evaluations at the end of that round."
    cumulative, total = {}, 0
    for entry in results.get("rounds", []):
        total += int(entry.get("evals_used") or 0)
        cumulative[int(entry["round"])] = total
    return cumulative


def history(run_dir: pathlib.Path) -> List[Tuple[int, Dict[str, Any]]]:
    "`[(evaluations_in_force_from, config)]`, oldest first, always non-empty."
    run_dir = pathlib.Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    config = copy.deepcopy(manifest["config"]["scoring_config"])
    out: List[Tuple[int, Dict[str, Any]]] = [(0, config)]

    trace_path = run_dir / "trace.jsonl"
    if not trace_path.exists():
        return out

    results = json.loads((run_dir / "results.json").read_text())
    at_round = _round_evals(results)

    for line in trace_path.read_text().splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("kind") != "action" or event.get("action_type") != ACTION_CONFIG:
            continue
        config = apply_patch(config, event.get("payload") or {})
        out.append((at_round.get(int(event.get("round", 0)), 0), config))
    return out


def config_at(run_dir: pathlib.Path, budget: Optional[int] = None) -> Dict[str, Any]:
    "The scoring config in force once the run had spent `budget` evaluations."
    entries = history(run_dir)
    if budget is None:
        return entries[-1][1]
    in_force = entries[0][1]
    for evals_from, config in entries:
        if evals_from <= budget:
            in_force = config
        else:
            break
    return in_force


def load_molecules(run_dir: pathlib.Path) -> List[Dict[str, Any]]:
    path = pathlib.Path(run_dir) / "molecules.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def score_with(
    config: Dict[str, Any], molecules: Sequence[Dict[str, Any]]
) -> Dict[str, float]:
    "Score `molecules` under `config`. Needs the property-model environment; see above."
    from agentic_ga.oracle.properties import DEFAULT_SCALE_SPEC, calculate_scaled_score

    spec = config.get("scale_spec") or DEFAULT_SCALE_SPEC
    components = config.get("manual_scoring_components", [])
    require_phenol = config.get("require_phenol", True)
    wanted = config.get("wanted_substructures", []) or []
    unwanted = config.get("unwanted_substructures", []) or []

    out: Dict[str, float] = {}
    for molecule in molecules:
        values = molecule.get("properties")
        if not values:
            continue
        out[molecule["smiles"]] = calculate_scaled_score(
            molecule["smiles"],
            components,
            values,
            require_phenol=require_phenol,
            wanted_substructures=wanted,
            unwanted_substructures=unwanted,
            spec=spec,
        )
    return out


def live_scores_at(
    run_dir: pathlib.Path, budget: Optional[int] = None
) -> Dict[str, float]:
    "Every molecule evaluated within `budget`, scored by the objective then in force."
    molecules = load_molecules(run_dir)
    if budget is not None:
        molecules = [m for m in molecules if int(m.get("index", 0)) <= budget]
    return score_with(config_at(run_dir, budget), molecules)


def replays_exactly(run_dir: pathlib.Path, tolerance: float = 1e-4) -> Tuple[int, int]:
    "`(molecules_checked, mismatches)` against the stored `live` column at full budget."
    molecules = load_molecules(run_dir)
    replayed = score_with(config_at(run_dir, None), molecules)
    checked = mismatched = 0
    for molecule in molecules:
        if molecule["smiles"] not in replayed:
            continue
        checked += 1
        if (
            abs(round(replayed[molecule["smiles"]], 5) - float(molecule["live"]))
            > tolerance
        ):
            mismatched += 1
    return checked, mismatched


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="replay the live objective of archived runs"
    )
    parser.add_argument("--root", type=pathlib.Path, default=paths.ARTIFACTS)
    parser.add_argument(
        "--check",
        action="store_true",
        help="replay every run at full budget and report mismatches",
    )
    args = parser.parse_args()

    if args.check:
        worst = 0
        for results in sorted(args.root.glob("*/seed*/results.json")):
            run_dir = results.parent
            checked, bad = replays_exactly(run_dir)
            worst = max(worst, bad)
            flag = "ok " if bad == 0 else "BAD"
            versions = len(history(run_dir))
            print(
                f"  {flag} {run_dir.parent.name:22s} {run_dir.name} "
                f"{checked:5d} molecules, {versions - 1} objective revisions, {bad} mismatches"
            )
        print("all runs replay exactly" if worst == 0 else f"MISMATCHES: {worst}")
        return 0 if worst == 0 else 1
    parser.error("nothing to do; pass --check")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
