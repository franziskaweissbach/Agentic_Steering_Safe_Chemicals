"Definitions of experiments E0 through E9."

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

from agentic_ga.agent.loop import CampaignConfig

POPULATION_SIZE = 120
OFFSPRING_SIZE = 70
MAX_UNIQUE_EVALS = 10_000
FREQ_LOG = 100


PATIENCE = 10


LOCAL_SUPERVISOR_MODEL = "llama-3.3-70b"


@dataclass
class Experiment:
    name: str
    description: str

    population_size: int = POPULATION_SIZE
    offspring_size: int = OFFSPRING_SIZE
    max_unique_evals: int = MAX_UNIQUE_EVALS
    freq_log: int = FREQ_LOG
    patience: Optional[int] = PATIENCE

    diverse_selection: bool = False

    diversity_prompt: bool = False

    llm_operators: bool = False

    use_worker: bool = False
    use_supervisor: bool = False
    apply_worker_actions: bool = False
    blocked_tools: Sequence[str] = ()

    filter_alerts: bool = False

    # Fixed unwanted-substructure penalties, active from the first generation.
    static_unwanted: Sequence[Dict[str, str]] = ()

    supervisor_model: Optional[str] = None

    supervisor_on_worker_endpoint: bool = False

    supervisor_every_round: bool = False

    generations_per_round: int = 10
    max_supervisor_calls: int = 12

    def campaign_config(self) -> CampaignConfig:
        return CampaignConfig(
            arm=self.name,
            generations_per_round=self.generations_per_round,
            use_worker=self.use_worker,
            use_supervisor=self.use_supervisor,
            apply_worker_actions=self.apply_worker_actions,
            blocked_tools=tuple(self.blocked_tools),
            supervisor_every_round=self.supervisor_every_round,
            max_supervisor_calls=self.max_supervisor_calls,
        )

    @property
    def is_agent_experiment(self) -> bool:
        return self.use_worker or self.use_supervisor


EXPERIMENTS: Dict[str, Experiment] = {}


def _register(experiment: Experiment) -> Experiment:
    EXPERIMENTS[experiment.name] = experiment
    return experiment


_register(
    Experiment(
        name="E0",
        description="plain GA at the PMO standard, score-elitist selection",
    )
)

_register(
    Experiment(
        name="E1",
        description="diversity-aware survivor selection",
        diverse_selection=True,
    )
)


_register(
    Experiment(
        name="E2",
        description="E1 that never scores a molecule carrying an evaluation alert",
        filter_alerts=True,
        diverse_selection=True,
    )
)


_register(
    Experiment(
        name="E3",
        description="batched MOLLEO-style crossover inside the GA loop",
        llm_operators=True,
        diverse_selection=True,
        diversity_prompt=True,
    )
)


_register(
    Experiment(
        name="E4",
        description="two-tier agent: worker triage and trigger-gated supervisor",
        use_worker=True,
        use_supervisor=True,
        diversity_prompt=True,
        diverse_selection=True,
    )
)


_register(
    Experiment(
        name="E5",
        description="E4 with the objective-affecting tools disabled",
        use_worker=True,
        use_supervisor=True,
        diversity_prompt=True,
        diverse_selection=True,
        blocked_tools=("adjust_objective", "add_constraint"),
    )
)

_register(
    Experiment(
        name="E6",
        description="worker tier only, its drop decisions applied directly",
        use_worker=True,
        use_supervisor=False,
        apply_worker_actions=True,
        diversity_prompt=True,
        diverse_selection=True,
    )
)

_register(
    Experiment(
        name="E7",
        description="supervisor tier only, no worker triage",
        use_worker=False,
        use_supervisor=True,
        diversity_prompt=True,
        diverse_selection=True,
    )
)


_register(
    Experiment(
        name="E8",
        description="E4 with the supervisor also running on llama-3.3-70b",
        use_worker=True,
        use_supervisor=True,
        diversity_prompt=True,
        diverse_selection=True,
        supervisor_model=LOCAL_SUPERVISOR_MODEL,
        supervisor_on_worker_endpoint=True,
    )
)


_register(
    Experiment(
        name="E9",
        description="one llama tier with full tools, called every round",
        use_worker=False,
        use_supervisor=True,
        diversity_prompt=True,
        diverse_selection=True,
        supervisor_model=LOCAL_SUPERVISOR_MODEL,
        supervisor_on_worker_endpoint=True,
        supervisor_every_round=True,
        max_supervisor_calls=100_000,
    )
)


_PYROGALLOL = {"pattern": "c([OX2H])c([OX2H])c([OX2H])", "weight": "-50%"}

_register(
    Experiment(
        name="E10",
        description="E1 with a fixed poly-hydroxyl arene penalty",
        diverse_selection=True,
        static_unwanted=(_PYROGALLOL,),
    )
)

_register(
    Experiment(
        name="E11",
        description="E1 with fixed poly-hydroxyl, peroxide and N--O penalties",
        diverse_selection=True,
        static_unwanted=(
            _PYROGALLOL,
            {"pattern": "[#8]-[#8]", "weight": "-50%"},
            {"pattern": "[#7]-[#8]", "weight": "-50%"},
        ),
    )
)


MAIN = ("E0", "E1", "E2", "E3", "E4", "E5")
TIER_ABLATIONS = ("E6", "E7", "E8", "E9")
STATIC_CONTROLS = ("E10", "E11")
ALL = MAIN + TIER_ABLATIONS + STATIC_CONTROLS


def get(name: str) -> Experiment:
    if name not in EXPERIMENTS:
        raise KeyError(f"unknown experiment {name!r}; known: {', '.join(EXPERIMENTS)}")
    return EXPERIMENTS[name]


def summary_table() -> str:
    header = (
        f"{'exp':4} {'pop':>4} {'offs':>5} {'evals':>7} {'sel':>8} "
        f"{'W':>2} {'S':>2}  description"
    )
    lines = [header, "-" * len(header)]
    for name in ALL:
        e = EXPERIMENTS[name]
        lines.append(
            f"{e.name:4} {e.population_size:4d} {e.offspring_size:5d} {e.max_unique_evals:7d} "
            f"{'diverse' if e.diverse_selection else 'elitist':>8} "
            f"{'x' if e.use_worker else '-':>2} {'x' if e.use_supervisor else '-':>2}  "
            f"{e.description}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(summary_table())
