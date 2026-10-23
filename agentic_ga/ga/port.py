"Population-port interface and campaign state records."

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence, runtime_checkable

ORIGIN_START = "start"
ORIGIN_GA = "ga"
ORIGIN_LLM_MUTATION = "llm_mutation"
ORIGIN_LLM_CROSSOVER = "llm_crossover"
ORIGIN_MANUAL = "manual"


@dataclass(frozen=True)
class Molecule:
    "One scored population member."

    smiles: str
    score: Optional[float] = None
    properties: Dict[str, float] = field(default_factory=dict)
    breakdown: Dict[str, float] = field(default_factory=dict)
    alerts: Sequence[str] = ()
    origin: str = ORIGIN_GA
    generation: int = 0

    @property
    def is_hard_fail(self) -> bool:
        return self.score is not None and self.score < 0.0


@dataclass
class AdvanceResult:
    "What one `advance_ga` call cost and produced."

    generations_run: int
    generation: int
    unique_evals: int
    new_molecules: int
    best_score: Optional[float]
    gen_info: List[Dict[str, Any]] = field(default_factory=list)
    stopped_reason: Optional[str] = None


@dataclass
class ConfigPatch:
    "A requested change to the scoring configuration."

    weights: Dict[str, float] = field(default_factory=dict)
    scale_spec: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    wanted_substructures: List[Dict[str, Any]] = field(default_factory=list)
    unwanted_substructures: List[Dict[str, Any]] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not (
            self.weights
            or self.scale_spec
            or self.wanted_substructures
            or self.unwanted_substructures
        )


@runtime_checkable
class PopulationPort(Protocol):
    "The affordance surface. Nothing outside it may be called."

    def get_population(self) -> List[Molecule]:
        "The current population, best score first."
        ...

    def get_scoring_config(self) -> Dict[str, Any]:
        "The live scoring configuration (components, weights, scale spec, constraints)."
        ...

    def get_state(self) -> Dict[str, Any]:
        "Round, generation, unique evaluations used, and the remaining budget."
        ...

    def set_round(self, index: int) -> None:
        "Tell the port which round it is, so logged actions carry the right round number."
        ...

    def advance_ga(
        self, n_generations: int = 1, seed: Optional[int] = None
    ) -> AdvanceResult:
        "Run `n_generations` of the GA."
        ...

    def delete_molecules(self, smiles: Sequence[str], reason: str = "") -> int:
        "Remove molecules from the population and return the removal count."
        ...

    def add_molecules(
        self, smiles: Sequence[str], origin: str = ORIGIN_MANUAL
    ) -> List[Molecule]:
        "Score and insert molecules. Invalid or duplicate entries are dropped."
        ...

    def mutate_llm(
        self, smiles: str, instruction: str = "", n: int = 5
    ) -> List[Molecule]:
        "LLM-proposed analogs of one parent, scored but not yet inserted."
        ...

    def crossover_llm(
        self, smiles1: str, smiles2: str, instruction: str = "", n: int = 5
    ) -> List[Molecule]:
        "LLM-proposed hybrids of two parents, scored but not yet inserted."
        ...

    def update_scoring_config(self, patch: ConfigPatch) -> Dict[str, Any]:
        "Apply a scoring change. Returns the resulting configuration."
        ...

    def log_action(
        self, action_type: str, payload: Optional[Dict[str, Any]] = None
    ) -> None:
        "Append to the activity log, so agent and human interventions are one record."
        ...


ACTION_ADVANCE = "agent:advance_ga"
ACTION_DELETE = "agent:delete_molecules"
ACTION_ADD = "agent:add_molecules"
ACTION_MUTATE = "agent:mutate_llm"
ACTION_CROSSOVER = "agent:crossover_llm"
ACTION_CONFIG = "agent:update_scoring_config"
ACTION_ESCALATE = "agent:ask_expert"
ACTION_NOTE = "agent:note"
ACTION_STOP = "agent:stop_campaign"
