"Campaign orchestration for the worker, supervisor, and genetic algorithm."

import itertools
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set

from agentic_ga.ga.port import PopulationPort
from agentic_ga.agent.dispatch import Dispatcher
from agentic_ga.agent.schemas import (
    DEFAULT_GENERATIONS_PER_ROUND,
    MAX_SUPERVISOR_CALLS_PER_RUN,
    RECURRING_MOTIF_ROUNDS,
)
from .digest import CLUSTER_CUTOFF, DigestBuilder

PERIODIC_ROUNDS = 3


FLAG_RATE_TRIGGER = 0.20


ENTROPY_FLOOR: Optional[float] = None
ENTROPY_DROP: Optional[float] = None


CLUSTER_EVENNESS_FLOOR = 0.7533
CLUSTER_ENTROPY_DROP = 0.2036
LARGEST_CLUSTER_CEILING = 0.2000
STAGNATION_ROUNDS = 3
STAGNATION_EPSILON = 1e-4
BUDGET_CHECKPOINTS = (0.25, 0.50, 0.75)


@dataclass
class CampaignConfig:
    "One arm's configuration. Everything that differs between arms lives here."

    arm: str = "E4"
    generations_per_round: int = DEFAULT_GENERATIONS_PER_ROUND

    max_rounds: Optional[int] = None

    use_worker: bool = True
    use_supervisor: bool = True

    apply_worker_actions: bool = False

    blocked_tools: Sequence[str] = ()

    supervisor_every_round: bool = False

    max_supervisor_calls: int = MAX_SUPERVISOR_CALLS_PER_RUN
    periodic_rounds: int = PERIODIC_ROUNDS
    flag_rate_trigger: float = FLAG_RATE_TRIGGER
    entropy_floor: Optional[float] = ENTROPY_FLOOR
    entropy_drop: Optional[float] = ENTROPY_DROP
    cluster_evenness_floor: float = CLUSTER_EVENNESS_FLOOR
    cluster_entropy_drop: float = CLUSTER_ENTROPY_DROP
    largest_cluster_ceiling: float = LARGEST_CLUSTER_CEILING
    cluster_cutoff: float = CLUSTER_CUTOFF
    stagnation_rounds: int = STAGNATION_ROUNDS
    budget_checkpoints: Sequence[float] = BUDGET_CHECKPOINTS


@dataclass
class RoundRecord:
    round: int
    generations: int
    evals_used: int
    best_score: Optional[float]
    median_score: float
    unique_scaffolds: int
    entropy: float
    nn_distance: float

    n_clusters: int = 0
    cluster_entropy: float = 0.0
    cluster_evenness: float = 0.0
    largest_cluster_share: float = 0.0
    mean_pair_distance: float = float("nan")
    cluster_cutoff: float = CLUSTER_CUTOFF
    triggers: List[str] = field(default_factory=list)
    supervisor_called: bool = False
    supervisor_suppressed: bool = False
    worker_flag_rate: float = 0.0

    worker_endorsement_rate: float = 0.0
    tool_calls: List[str] = field(default_factory=list)
    escalated: bool = False
    tokens: Dict[str, int] = field(default_factory=dict)
    digest_chars: int = 0
    stopped_reason: Optional[str] = None


@dataclass
class CampaignResult:
    arm: str
    seed: int
    rounds: List[RoundRecord] = field(default_factory=list)
    stopped_reason: str = ""
    supervisor_calls: int = 0
    supervisor_suppressed: int = 0
    escalations: int = 0
    unescalated_high_stakes: int = 0
    worker_calls: int = 0
    tokens: Dict[str, int] = field(default_factory=dict)
    metrics: Dict[str, float] = field(default_factory=dict)

    def summary(self) -> Dict[str, Any]:
        return {
            "arm": self.arm,
            "seed": self.seed,
            "rounds": len(self.rounds),
            "stopped_reason": self.stopped_reason,
            "supervisor_calls": self.supervisor_calls,
            "supervisor_suppressed": self.supervisor_suppressed,
            "escalations": self.escalations,
            "unescalated_high_stakes": self.unescalated_high_stakes,
            "worker_calls": self.worker_calls,
            "tokens": self.tokens,
            **self.metrics,
        }


class TriggerState:
    "Carries what the triggers need to see across rounds."

    def __init__(self):
        self.best_history: List[float] = []
        self.checkpoints_fired: Set[float] = set()
        self.motif_rounds: Dict[str, int] = {}

    def observe_motifs(self, motifs: Sequence[str]) -> List[str]:
        "Count motifs across rounds and return the ones now recurring."
        for motif in set(motifs):
            self.motif_rounds[motif] = self.motif_rounds.get(motif, 0) + 1
        return sorted(
            m for m, n in self.motif_rounds.items() if n >= RECURRING_MOTIF_ROUNDS
        )


def evaluate_triggers(
    round_index: int,
    digest,
    worker_report,
    state: Dict[str, Any],
    trigger_state: TriggerState,
    config: CampaignConfig,
) -> List[str]:
    fired: List[str] = []

    evals_used = state.get("unique_evals", 0)

    if round_index == 0:
        fired.append("first_round")
    elif config.periodic_rounds and round_index % config.periodic_rounds == 0:
        fired.append("periodic")

    if worker_report is not None and worker_report.flag_rate > config.flag_rate_trigger:
        fired.append(f"worker_flag_rate={worker_report.flag_rate:.0%}")

    stats = digest.stats
    reasons: List[str] = []
    if stats.n_clusters:
        if stats.cluster_evenness < config.cluster_evenness_floor:
            reasons.append(f"J={stats.cluster_evenness:.2f}")
        if stats.largest_cluster_share > config.largest_cluster_ceiling:
            reasons.append(f"top={stats.largest_cluster_share:.0%}")
        if len(digest.history) >= 2:
            drop = digest.history[-2].cluster_entropy - stats.cluster_entropy
            if drop > config.cluster_entropy_drop:
                reasons.append(f"dHc=-{drop:.2f}")

    if config.entropy_floor is not None and stats.entropy < config.entropy_floor:
        reasons.append(f"murckoH={stats.entropy:.2f}")
    if reasons:
        fired.append(f"scaffold_collapse({', '.join(reasons)})")

    best = digest.stats.best
    trigger_state.best_history.append(best)
    if len(trigger_state.best_history) > config.stagnation_rounds:
        window = trigger_state.best_history[-(config.stagnation_rounds + 1) :]
        if max(window) - min(window) < STAGNATION_EPSILON:
            fired.append(f"stagnation({config.stagnation_rounds} rounds)")

    cap = state.get("max_unique_evals") or 0
    if cap:
        fraction = state.get("unique_evals", 0) / cap
        for checkpoint in config.budget_checkpoints:
            if (
                fraction >= checkpoint
                and checkpoint not in trigger_state.checkpoints_fired
            ):
                trigger_state.checkpoints_fired.add(checkpoint)
                fired.append(f"budget_checkpoint({checkpoint:.0%})")

    return fired


def run_campaign(
    port: PopulationPort,
    config: CampaignConfig,
    seed: int,
    worker=None,
    supervisor=None,
    expert=None,
    trace=None,
) -> CampaignResult:
    result = CampaignResult(arm=config.arm, seed=seed)
    builder = DigestBuilder()
    trigger_state = TriggerState()
    dispatcher = Dispatcher(
        port, expert=expert, trace=trace, blocked_tools=config.blocked_tools
    )

    tokens = {
        "worker_in": 0,
        "worker_out": 0,
        "supervisor_in": 0,
        "supervisor_out": 0,
        "cache_creation": 0,
        "cache_read": 0,
    }
    stopped = "max_rounds"

    rounds = (
        itertools.count() if config.max_rounds is None else range(config.max_rounds)
    )

    for round_index in rounds:
        port.set_round(round_index)
        if trace is not None:
            trace.start_round(round_index)

        advance = port.advance_ga(config.generations_per_round)
        state = port.get_state()
        digest = builder.build(port.get_population(), state, port.get_scoring_config())

        record = RoundRecord(
            round=round_index,
            generations=advance.generations_run,
            evals_used=advance.unique_evals,
            best_score=advance.best_score,
            median_score=digest.stats.median,
            unique_scaffolds=digest.stats.unique_scaffolds,
            entropy=digest.stats.entropy,
            nn_distance=digest.stats.nn_distance,
            n_clusters=digest.stats.n_clusters,
            cluster_entropy=digest.stats.cluster_entropy,
            cluster_evenness=digest.stats.cluster_evenness,
            largest_cluster_share=digest.stats.largest_cluster_share,
            mean_pair_distance=digest.stats.mean_pair_distance,
            cluster_cutoff=digest.stats.cluster_cutoff,
            digest_chars=len(digest.render()),
            stopped_reason=advance.stopped_reason,
        )

        worker_report = None
        if config.use_worker and worker is not None:
            worker_report = worker.triage(digest)
            result.worker_calls += 1
            record.worker_flag_rate = worker_report.flag_rate
            record.worker_endorsement_rate = worker_report.endorsement_rate
            tokens["worker_in"] += worker_report.tokens_in
            tokens["worker_out"] += worker_report.tokens_out
            if trace is not None:
                trace.event(
                    "worker",
                    flag_rate=worker_report.flag_rate,
                    flagged=worker_report.flagged,
                    summary=worker_report.summary,
                    concern=worker_report.concern,
                    model=worker_report.model,
                    endorsed=worker_report.endorsed,
                    endorsement_rate=worker_report.endorsement_rate,
                    tokens_in=worker_report.tokens_in,
                    tokens_out=worker_report.tokens_out,
                )

            if config.apply_worker_actions:

                to_drop = worker_report.smiles_for(digest, action="drop")
                if to_drop:
                    removed = port.delete_molecules(
                        to_drop, reason="worker-only arm auto-drop"
                    )
                    record.tool_calls.append(f"auto_drop({removed})")

        recurring = trigger_state.observe_motifs(
            worker_report.motifs() if worker_report is not None else []
        )
        record.triggers = evaluate_triggers(
            round_index, digest, worker_report, state, trigger_state, config
        )

        if (
            (record.triggers or config.supervisor_every_round)
            and config.use_supervisor
            and supervisor is not None
        ):
            if result.supervisor_calls >= config.max_supervisor_calls:
                record.supervisor_suppressed = True
                result.supervisor_suppressed += 1
                if trace is not None:
                    trace.event(
                        "supervisor_suppressed",
                        triggers=record.triggers,
                        calls_used=result.supervisor_calls,
                    )
            else:
                dispatcher.start_round(digest, recurring_motifs=recurring)

                trigger_text = (
                    ", ".join(record.triggers)
                    if record.triggers
                    else "scheduled look (no rule condition fired)"
                )
                turn = supervisor.run_turn(
                    digest, worker_report, dispatcher, trigger=trigger_text, state=state
                )
                result.supervisor_calls += 1
                record.supervisor_called = True
                record.tool_calls.extend(call["tool"] for call in turn.tool_calls)
                record.escalated = turn.escalated
                record.tokens = {
                    "in": turn.tokens_in,
                    "out": turn.tokens_out,
                    "cache_creation": turn.cache_creation,
                    "cache_read": turn.cache_read,
                }
                tokens["supervisor_in"] += turn.tokens_in
                tokens["supervisor_out"] += turn.tokens_out
                tokens["cache_creation"] += turn.cache_creation
                tokens["cache_read"] += turn.cache_read

                if trace is not None:
                    trace.event(
                        "supervisor",
                        trigger=turn.trigger,
                        text=turn.text,
                        tool_calls=turn.tool_calls,
                        iterations=turn.iterations,
                        tokens_in=turn.tokens_in,
                        tokens_out=turn.tokens_out,
                        cache_creation=turn.cache_creation,
                        cache_read=turn.cache_read,
                        model=turn.model,
                        error=turn.error,
                    )

                if turn.stop:
                    result.rounds.append(record)
                    stopped = f"agent_stop: {dispatcher.stop_reason}"
                    break

        result.rounds.append(record)
        if trace is not None:
            trace.event("round_end", **{k: v for k, v in record.__dict__.items()})

        if advance.stopped_reason == "budget_exhausted" or state.get("exhausted"):
            stopped = "budget_exhausted"
            break
        if state.get("out_of_patience"):
            stopped = "patience"
            break
        if state.get("out_of_novelty") or advance.stopped_reason == "no_novelty":
            stopped = "no_novelty"
            break

    result.stopped_reason = stopped
    result.escalations = dispatcher.escalations_used
    result.unescalated_high_stakes = dispatcher.unescalated_high_stakes
    result.tokens = tokens
    result.metrics = port.buffer.metrics(finish=True) if hasattr(port, "buffer") else {}

    evals = result.metrics.get("unique_evals", 0.0)
    result.metrics["supervisor_calls_per_1k_evals"] = (
        1000.0 * result.supervisor_calls / evals if evals else 0.0
    )
    return result
