"Run one registered experiment and write its artifacts."

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from agentic_ga.ga.inproc import InProcessGA, default_config  # noqa: E402
from agentic_ga.agent.loop import CampaignConfig, run_campaign  # noqa: E402
from agentic_ga.agent.trace import Trace, content_hash, file_hash  # noqa: E402
from agentic_ga.experiments import registry  # noqa: E402
from agentic_ga.experiments import start_population  # noqa: E402
from agentic_ga.ga.selection import make_diverse_selection  # noqa: E402
from agentic_ga import paths

ARTIFACTS = paths.ARTIFACTS
ALERTS_PATH = paths.DATA / "structural_alerts.json"


DEFAULT_CACHE = ARTIFACTS / "property_cache.sqlite"


def load_alert_config() -> List[Dict[str, str]]:
    frozen = json.loads(ALERTS_PATH.read_text())
    return [{"name": a["name"], "pattern": a["pattern"]} for a in frozen["alerts"]]


def build_expert(operator, queue):
    "The deterministic reference expert, behind the timeout fallback."
    from agentic_ga.agent.escalation import (
        KBOracleExpert,
        KnowledgeBase,
        TimeoutFallbackExpert,
    )

    return TimeoutFallbackExpert(
        KBOracleExpert(
            kb=KnowledgeBase(),
            renderer=(operator.render if operator is not None else None),
            queue=queue,
        )
    )


def run(
    experiment_name: str,
    seed: int,
    evals: Optional[int] = None,
    rounds: Optional[int] = None,
    dry_run: bool = False,
    out_dir: Optional[pathlib.Path] = None,
    cache_path: Optional[pathlib.Path] = None,
    batch_size: int = 5,
    supervisor_model: Optional[str] = None,
    worker_model: Optional[str] = None,
    supervisor_base_url: Optional[str] = None,
    worker_base_url: Optional[str] = None,
    generations_per_round: Optional[int] = None,
    population_size: Optional[int] = None,
    offspring_size: Optional[int] = None,
    patience: Optional[int] = None,
) -> Dict[str, Any]:
    arm = registry.get(experiment_name)
    directory = out_dir or (ARTIFACTS / experiment_name / f"seed{seed:02d}")

    supervisor_model = supervisor_model or arm.supervisor_model

    supervisor_api_key = None
    if (
        arm.supervisor_on_worker_endpoint
        and supervisor_base_url is None
        and not dry_run
    ):
        from agentic_ga.agent.worker import resolve_worker_endpoint

        supervisor_base_url, supervisor_api_key = resolve_worker_endpoint(
            worker_base_url
        )
        if not supervisor_base_url:
            raise SystemExit(
                f"{experiment_name} runs its supervisor on the worker's server, but no worker "
                f"endpoint is configured. Set WORKER_BASE_URL, pass --worker-base-url, or pass "
                f"--supervisor-base-url to put the supervisor somewhere else."
            )

    start_dir = (
        start_population.ALERT_FILTERED_DIR
        if arm.filter_alerts
        else start_population.DEFAULT_DIR
    )
    starting = start_population.load(seed, start_dir)
    max_evals = evals or arm.max_unique_evals

    config = default_config(alerts=[])

    if arm.static_unwanted:
        from rdkit import Chem

        for entry in arm.static_unwanted:
            if Chem.MolFromSmarts(entry["pattern"]) is None:
                raise ValueError(
                    f"{arm.name}: invalid SMARTS {entry['pattern']!r}"
                )
        config["unwanted_substructures"] = [dict(e) for e in arm.static_unwanted]

    reject_patterns = []
    if arm.filter_alerts:
        from rdkit import Chem

        reject_patterns = [
            Chem.MolFromSmarts(a["pattern"]) for a in load_alert_config()
        ]
        if any(p is None for p in reject_patterns):
            raise ValueError(
                "frozen alert set has unparseable SMARTS; cannot build the filter"
            )

    from agentic_ga.oracle.cache import PropertyCache

    cache = PropertyCache(str(cache_path or DEFAULT_CACHE))

    operator = None
    worker = None
    supervisor = None
    offspring_gen = None

    from agentic_ga.agent.schemas import TOOLS

    tools = list(TOOLS)

    if dry_run:
        from agentic_ga.agent.supervisor import ScriptedSupervisor
        from agentic_ga.agent.worker import RuleBasedWorker

        if arm.use_worker:
            worker = RuleBasedWorker()
        if arm.use_supervisor:
            supervisor = ScriptedSupervisor(script=_dry_run_script(), tools=tools)
    else:
        if arm.use_worker:
            from agentic_ga.agent.worker import make_worker

            worker = make_worker(worker_model, base_url=worker_base_url)
        if arm.use_supervisor:
            from agentic_ga.agent.supervisor import make_supervisor

            supervisor = make_supervisor(
                supervisor_model,
                base_url=supervisor_base_url,
                tools=tools,
                **({"api_key": supervisor_api_key} if supervisor_api_key else {}),
            )

    if arm.llm_operators or arm.is_agent_experiment:

        if dry_run:
            operator = _StubOperator()
        else:
            from agentic_ga.ga.operators import make_operator

            operator = make_operator(
                worker_model,
                base_url=worker_base_url,
                diversity_prompt=arm.diversity_prompt,
            )

    from agentic_ga.agent.escalation import HumanQueue

    queue = HumanQueue(directory / "expert.jsonl")
    expert = build_expert(operator, queue)

    campaign_config: CampaignConfig = arm.campaign_config()
    if rounds is not None:
        campaign_config.max_rounds = rounds

    if generations_per_round is not None:
        campaign_config.generations_per_round = generations_per_round

    trace = Trace(
        directory,
        arm=experiment_name,
        seed=seed,
        config={
            "experiment": arm.__dict__ | {"blocked_tools": list(arm.blocked_tools)},
            "campaign": campaign_config.__dict__
            | {
                "blocked_tools": list(campaign_config.blocked_tools),
                "budget_checkpoints": list(campaign_config.budget_checkpoints),
            },
            "max_unique_evals": max_evals,
            "scoring_config": {k: v for k, v in config.items() if k != "alerts"},
            "n_alerts_filtered": len(reject_patterns),
            "start_population": start_population.manifest(seed, start_dir),
            "alerts_file_hash": file_hash(ALERTS_PATH),
            "dry_run": dry_run,
            "scale_overridden": bool(
                generations_per_round or population_size or offspring_size
            ),
            "population_size": population_size or arm.population_size,
            "offspring_size": offspring_size or arm.offspring_size,
            "patience": arm.patience if patience is None else patience,
            "patience_overridden": patience is not None,
            "worker": type(worker).__name__ if worker else None,
            "worker_model": getattr(worker, "model", None),
            "worker_base_url": getattr(worker, "base_url", None),
            "supervisor_base_url": getattr(supervisor, "base_url", None),
            "supervisor": type(supervisor).__name__ if supervisor else None,
            "supervisor_model": getattr(supervisor, "model", None),
            "supervisor_provider": getattr(supervisor, "provider", None),
            "supervisor_tools": [t["name"] for t in tools],
            "supervisor_history_turns": getattr(supervisor, "history_turns", None),
            "operator_batch_size": batch_size if arm.llm_operators else None,
            "diverse_selection": arm.diverse_selection,
            "diversity_prompt": arm.diversity_prompt,
            "static_unwanted": [dict(e) for e in arm.static_unwanted] or None,
        },
    )

    port = InProcessGA(
        starting_smiles=starting,
        seed=seed,
        config=config,
        population_size=population_size or arm.population_size,
        offspring_size=offspring_size or arm.offspring_size,
        max_unique_evals=max_evals,
        freq_log=arm.freq_log,
        patience=arm.patience if patience is None else patience,
        property_provider=cache.provider,
        selection_func=make_diverse_selection() if arm.diverse_selection else None,
        offspring_gen_func=offspring_gen,
        reject_patterns=reject_patterns,
        llm_mutate=(operator.mutate if operator is not None else None),
        llm_crossover=(operator.crossover if operator is not None else None),
        trace=trace,
    )

    if arm.llm_operators and operator is not None:
        from agentic_ga.ga.operators import make_llm_offspring_gen

        offspring_gen = make_llm_offspring_gen(
            operator, config, batch_size=batch_size, score_of=port.buffer.live_score
        )
        port.offspring_gen_func = offspring_gen

    result = run_campaign(
        port,
        campaign_config,
        seed=seed,
        worker=worker,
        supervisor=supervisor,
        expert=expert,
        trace=trace,
    )

    top = port.buffer.best(100)

    top_live = port.buffer.best_live(100)
    properties = {
        smiles: port._detail.get(smiles, {}).get("properties", {})
        for smiles, _ in list(top) + list(top_live)
    }
    payload = {
        "experiment": experiment_name,
        "seed": seed,
        "summary": result.summary(),
        "rounds": [record.__dict__ for record in result.rounds],
        "checkpoints": [c.__dict__ for c in port.buffer.checkpoints],
        "top_100": [[smiles, score] for smiles, score in top],
        "top_100_live": [[smiles, score] for smiles, score in top_live],
        "properties": properties,
        "cache_stats": cache.stats(),
        "operator_stats": operator.stats() if hasattr(operator, "stats") else {},
        "offspring_stats": getattr(offspring_gen, "stats", None),
        "expert_queries": len(queue.records),
    }
    (directory / "results.json").write_text(json.dumps(payload, indent=1, default=str))

    with (directory / "molecules.jsonl").open("w") as handle:
        for smiles, (live, index) in port.buffer.mol_buffer.items():
            detail = port._detail.get(smiles, {})
            handle.write(
                json.dumps(
                    {
                        "smiles": smiles,
                        "live": live,
                        "reference": port.buffer.reference.get(smiles, live),
                        "index": index,
                        "properties": detail.get("properties", {}),
                        "breakdown": detail.get("breakdown", {}),
                        "alerts": detail.get("alerts", []),
                        "origin": port._origin.get(smiles),
                    },
                    default=str,
                )
                + "\n"
            )

    trace.finish(**result.summary(), results_hash=content_hash(payload["top_100"]))
    return payload


def _dry_run_script() -> List[List[Dict[str, Any]]]:
    "A fixed supervisor script that exercises every dispatcher path."
    return [
        [
            {
                "tool": "note",
                "input": {"assessment": "initial look", "plan": "watch BDE gaming"},
            }
        ],
        [
            {"tool": "inspect_population", "input": {"order_by": "d_BDE", "limit": 5}},
            {
                "tool": "inspect_population",
                "input": {
                    "order_by": "similarity",
                    "similar_to": "Oc1ccccc1",
                    "limit": 5,
                },
            },
            {
                "tool": "adjust_objective",
                "input": {
                    "weights": {"Prob RB": 1.5},
                    "rationale": "biodegradability is flat",
                },
            },
        ],
        [
            {
                "tool": "ask_expert",
                "input": {
                    "question": "Should the gem-diol motif be penalised?",
                    "options": [
                        "Penalise it with an unwanted-substructure constraint",
                        "Keep it and continue",
                    ],
                    "context_smiles": [],
                    "why": "recurring motif the worker keeps flagging",
                },
            }
        ],
        [
            {
                "tool": "add_constraint",
                "input": {
                    "pattern": "[CX4]([OX2H])([OX2H])",
                    "weight": "-40%",
                    "unwanted": True,
                    "rationale": "gem-diols are hydrolytically unstable",
                },
            }
        ],
        [
            {
                "tool": "prune_population",
                "input": {"smiles": [], "rationale": "no-op path"},
            }
        ],
    ]


class _StubOperator:
    "Deterministic stand-in for the LLM operator. Dry runs only."

    def __init__(self):
        self.calls = 0

    def mutate(
        self, smiles: str, instruction: str = "", n: int = 5, config=None
    ) -> List[str]:
        from mol_ga.graph_ga.gen_candidates import mutate as graph_mutate
        import random

        self.calls += 1
        rng = random.Random(hash(smiles) % (2**31))
        out = []
        for _ in range(n * 3):
            child = graph_mutate(smiles, rng)
            if child and child not in out:
                out.append(child)
            if len(out) >= n:
                break
        return out

    def crossover(
        self,
        smiles1: str,
        smiles2: str,
        instruction: str = "",
        n: int = 5,
        config=None,
        score1=None,
        score2=None,
    ) -> List[str]:
        from mol_ga.graph_ga.gen_candidates import reproduce
        import random

        self.calls += 1
        rng = random.Random((hash(smiles1) ^ hash(smiles2)) % (2**31))
        out = []
        for _ in range(n * 3):
            child = reproduce(smiles1, smiles2, 0.05, rng)
            if child and child not in out:
                out.append(child)
            if len(out) >= n:
                break
        return out

    def render(self, prompt: str) -> None:
        return None

    def stats(self) -> Dict[str, int]:
        return {"llm_calls": self.calls, "stub": 1}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument("--experiment", choices=list(registry.ALL))
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--evals",
        type=int,
        default=None,
        help="override the unique-evaluation budget (for pilots)",
    )
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="rule-based worker and scripted supervisor; no API keys needed",
    )
    parser.add_argument(
        "--generations-per-round",
        type=int,
        default=None,
        help="development: shrink the GA so triggers and escalation fire within "
        "a small budget. Recorded as scale_overridden in the manifest.",
    )
    parser.add_argument(
        "--population-size",
        type=int,
        default=None,
        help="development: override the population size",
    )
    parser.add_argument(
        "--offspring-size",
        type=int,
        default=None,
        help="development: override the offspring size",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="generations of a stale top-100 mean to tolerate before stopping. "
        "PMO's rule: the top-100 mean over live scores is compared against "
        "the previous generation's, and an improvement below 1e-3 counts as "
        "stale. The default is 10; the selected value is recorded in the manifest.",
    )
    parser.add_argument("--out", type=pathlib.Path, default=None)
    parser.add_argument("--cache", type=pathlib.Path, default=None)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=5,
        help="E3 operator batching: children per LLM call. 1 reproduces "
        "MOLLEO's own call accounting; the reported runs used 5",
    )
    parser.add_argument(
        "--supervisor-model",
        type=str,
        default=None,
        help="supervisor model name. With no base URL, 'claude-*' uses "
        "Anthropic and 'gemini-*' uses Google; behind a gateway it is "
        "whatever name that gateway serves.",
    )
    parser.add_argument(
        "--supervisor-base-url",
        type=str,
        default=None,
        help="OpenAI-compatible endpoint for the SUPERVISOR ONLY. Overrides "
        "SUPERVISOR_BASE_URL.",
    )
    parser.add_argument(
        "--worker-model",
        type=str,
        default=None,
        help="worker (and LLM-operator) model name. Defaults to " "llama-3.3-70b.",
    )
    parser.add_argument(
        "--worker-base-url",
        type=str,
        default=None,
        help="OpenAI-compatible endpoint for the WORKER ONLY, e.g. a self-hosted "
        "vLLM or Ollama server. Overrides WORKER_BASE_URL. Deliberately "
        "separate from the supervisor endpoint.",
    )
    parser.add_argument("--list", action="store_true", dest="list_experiments")
    args = parser.parse_args()

    if args.list_experiments:
        print(registry.summary_table())
        return 0
    if args.experiment is None or args.seed is None:
        parser.error("--experiment and --seed are required unless you passed --list")

    payload = run(
        args.experiment,
        args.seed,
        evals=args.evals,
        rounds=args.rounds,
        dry_run=args.dry_run,
        out_dir=args.out,
        cache_path=args.cache,
        batch_size=args.batch_size,
        supervisor_model=args.supervisor_model,
        worker_model=args.worker_model,
        supervisor_base_url=args.supervisor_base_url,
        worker_base_url=args.worker_base_url,
        generations_per_round=args.generations_per_round,
        population_size=args.population_size,
        offspring_size=args.offspring_size,
        patience=args.patience,
    )
    summary = payload["summary"]
    print(
        f"\n{args.experiment} seed {args.seed}: {summary['rounds']} rounds, "
        f"stopped {summary['stopped_reason']}"
    )
    print(
        f"  unique evals   {summary.get('unique_evals', 0):.0f}/"
        f"{summary.get('max_unique_evals', 0):.0f}"
    )
    print(f"  auc_top10      {summary.get('auc_top10', 0):.4f}")
    print(
        f"  top1 / top10   {summary.get('top1', 0):.4f} / {summary.get('top10', 0):.4f}"
    )
    print(
        f"  supervisor     {summary['supervisor_calls']} calls "
        f"({summary['supervisor_suppressed']} suppressed)"
    )
    print(
        f"  escalations    {summary['escalations']} "
        f"(unescalated high-stakes: {summary['unescalated_high_stakes']})"
    )
    print(f"  tokens         {summary['tokens']}")

    offspring_stats = payload.get("offspring_stats")
    if offspring_stats:
        operator_stats = payload.get("operator_stats") or {}
        batches = offspring_stats["batches"]
        empty = offspring_stats["empty_batches"]
        llm = offspring_stats["llm_offspring"]
        graph_ga = offspring_stats["graph_ga_offspring"]

        slots = offspring_stats["llm_slots_filled"]
        total = slots + graph_ga
        share = slots / total if total else 0.0
        print(
            f"  operator       {operator_stats.get('llm_calls', 0)} calls, "
            f"{operator_stats.get('llm_failures', 0)} failed"
        )
        print(
            f"  offspring      {slots} slots filled by the LLM ({share:.0%}), {graph_ga} "
            f"backfilled by graph GA, over {batches} batches in "
            f"{offspring_stats['generations']} generations"
        )
        print(f"  distinct       {llm} distinct molecules from the LLM after dedup")
        print(
            f"  mutations      {offspring_stats['graph_ga_mutations']} applied at p_m="
            f"{offspring_stats['mutation_rate']}, {offspring_stats['lost_to_mutation']} "
            f"offspring lost to a failed mutation"
        )

        if total and share < 0.5:
            print(
                f"  WARNING        graph GA supplied most offspring ({1 - share:.0%}). E3 is "
                f"meant to measure inner-loop LLM use; check the endpoint before reporting"
            )
        if empty > 0.25 * batches:
            print(
                f"  WARNING        {empty}/{batches} batches ({empty / batches:.0%}) returned "
                f"no usable offspring; the rate remains high after accounting for invalid SMILES"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
