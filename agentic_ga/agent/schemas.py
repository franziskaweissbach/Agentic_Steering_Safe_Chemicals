"Shared data structures and default scoring configuration."

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

WEIGHT_CHANGE_FACTOR = 2.0

CONSTRAINT_PRUNE_FRACTION = 0.10

RECURRING_MOTIF_ROUNDS = 3

MAX_ESCALATIONS_PER_RUN = 5
MAX_ESCALATIONS_PER_ROUND = 1
MAX_SUPERVISOR_CALLS_PER_RUN = 12
CONFIDENCE_THRESHOLD = 0.60


TOOLS: List[Dict[str, Any]] = [
    {
        "name": "inspect_population",
        "description": (
            "Look at a slice of the current population in more detail than the digest shows. "
            "Set similar_to to rank by chemical similarity to a molecule you name -- that is "
            "how you explore the neighbourhood around a promising structure, or, with "
            "ascending true, find what is furthest from a scaffold that is taking over. "
            "Every response is truncated to at most 20 rows; narrow the query rather than "
            "asking for more."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "order_by": {
                    "type": "string",
                    "enum": [
                        "score",
                        "Prob RB",
                        "SAScore",
                        "BDE",
                        "IP",
                        "LogKow",
                        "d_Prob RB",
                        "d_SAScore",
                        "d_BDE",
                        "d_IP",
                        "d_LogKow",
                        "similarity",
                    ],
                    "description": "Sort key. A 'd_' prefix sorts by that objective's scaled "
                    "contribution rather than its raw value. 'similarity' "
                    "requires similar_to.",
                },
                "ascending": {
                    "type": "boolean",
                    "description": "Lowest first. Default false.",
                },
                "scaffold": {
                    "type": "string",
                    "description": "Restrict to one scaffold, e.g. 'S2' as labelled "
                    "in the digest.",
                },
                "has_alert": {
                    "type": "boolean",
                    "description": "Restrict to molecules with (true) or without "
                    "(false) a structural alert.",
                },
                "similar_to": {
                    "type": "string",
                    "description": "A SMILES. Adds a Sim column giving each row's "
                    "Tanimoto similarity (Morgan radius 2) to it. "
                    "Combines with the other filters.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Rows to return, at most 20.",
                },
            },
            "required": ["order_by"],
        },
    },
    {
        "name": "adjust_objective",
        "description": (
            "Change the scoring function: per-objective weights, and/or the knees and targets "
            "of the scaling shapes. Weights are relative; the score is a weighted mean of the "
            "scaled [0,1] values. Use this when the contribution breakdown shows the search "
            "is being driven by one axis while another is being ignored."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "weights": {
                    "type": "object",
                    "description": 'Objective name -> new weight, e.g. {"Prob RB": 2.0}. '
                    "Omit an objective to leave its weight unchanged.",
                    "additionalProperties": {"type": "number"},
                },
                "scale_spec": {
                    "type": "object",
                    "description": "Objective name -> partial shape override, e.g. "
                    '{"BDE": {"target": 82.0}} or '
                    '{"LogKow": {"high": 4.0}}.',
                    "additionalProperties": {"type": "object"},
                },
                "rationale": {
                    "type": "string",
                    "description": "Why, in one or two sentences. Recorded in the trace.",
                },
            },
            "required": ["rationale"],
        },
    },
    {
        "name": "add_constraint",
        "description": (
            "Add a SMARTS substructure reward or penalty to the scoring function. A negative "
            "weight penalises, a positive one rewards; a '%' suffix makes it multiplicative. "
            "Use this to suppress a motif the population is exploiting -- an instability, a "
            "toxicity or persistence liability, a group whose degradation product is worse than "
            "the parent, or a substructure that puts the molecule out of reach synthetically -- "
            "or to encourage one that makes the population more credible."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "SMARTS pattern."},
                "weight": {
                    "type": "string",
                    "description": "e.g. '-30%' to cut matching scores by 30%, or '0.1' "
                    "for a flat bonus. The base score is in [0,1], so a "
                    "flat adjustment above ~0.2 will dominate.",
                },
                "unwanted": {
                    "type": "boolean",
                    "description": "True to penalise the pattern, false to reward it.",
                },
                "rationale": {"type": "string"},
            },
            "required": ["pattern", "weight", "unwanted", "rationale"],
        },
    },
    {
        "name": "prune_population",
        "description": (
            "Delete specific molecules from the population. They stay in the evaluation record "
            "and are not re-charged if the GA rediscovers them; this only frees population "
            "slots so the search can move elsewhere."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "smiles": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Exact SMILES to remove, as shown in the digest.",
                },
                "rationale": {"type": "string"},
            },
            "required": ["smiles", "rationale"],
        },
    },
    {
        "name": "request_llm_edit",
        "description": (
            "Ask the chemist LLM operator for targeted analogs of one parent (mutation) or "
            "hybrids of two parents (crossover), then insert the valid ones into the "
            "population. Each proposal costs one oracle evaluation from the budget."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["mutation", "crossover"]},
                "smiles": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "One parent for a mutation, two for a crossover.",
                },
                "instruction": {
                    "type": "string",
                    "description": "What the edit should achieve, in chemical "
                    "terms: which liability to remove or property to "
                    "improve, and what must be preserved.",
                },
                "n": {
                    "type": "integer",
                    "description": "How many proposals, at most 5.",
                },
            },
            "required": ["kind", "smiles", "instruction"],
        },
    },
    {
        "name": "ask_expert",
        "description": (
            "Escalate one decision to the human chemist. Expensive and strictly rationed: at "
            "most 1 per round and 5 per campaign. The question must be closed-form with 2-4 "
            "options -- if you ask an open question, the chemist ends up doing the task rather "
            "than adjudicating a decision. Escalate only when you are genuinely uncertain, or "
            "when the decision is one of the pre-declared high-stakes classes."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "One closed question."},
                "options": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 2,
                    "maxItems": 4,
                },
                "context_smiles": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Up to 5 molecules the question is about. The "
                    "chemist sees their structures and properties.",
                },
                "why": {"type": "string", "description": "Why this needs a chemist."},
            },
            "required": ["question", "options", "why"],
        },
    },
    {
        "name": "note",
        "description": (
            "Record your reading of the situation and your plan for the next few rounds. Costs "
            "nothing and changes nothing; it is how the trace captures strategy rather than "
            "only actions."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "assessment": {"type": "string"},
                "plan": {"type": "string"},
            },
            "required": ["assessment"],
        },
    },
    {
        "name": "stop_campaign",
        "description": (
            "Stop the campaign before the budget is spent, because the search has converged or "
            "further spending is not justified. Unspent budget is carried forward in the "
            "reported metrics, so stopping early is neither rewarded nor punished."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"reason": {"type": "string"}},
            "required": ["reason"],
        },
    },
]

TOOL_NAMES = tuple(tool["name"] for tool in TOOLS)


READ_ONLY_TOOLS = ("inspect_population", "note")


DEFAULT_GENERATIONS_PER_ROUND = 10


@dataclass
class StakesVerdict:
    high: bool
    reasons: List[str]

    def __bool__(self) -> bool:
        return self.high


def classify_stakes(
    tool_name: str,
    tool_input: Dict[str, Any],
    current_weights: Optional[Dict[str, float]] = None,
    population_size: int = 0,
    would_prune: int = 0,
    recurring_motifs: Sequence[str] = (),
) -> StakesVerdict:
    "Is this action in a pre-declared high-stakes class?"
    reasons: List[str] = []
    weights = current_weights or {}

    def _as_mapping(value) -> Dict[str, Any]:
        return value if isinstance(value, dict) else {}

    def _as_number(value) -> Optional[float]:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    if tool_name == "adjust_objective":
        for prop, new_weight in _as_mapping(tool_input.get("weights")).items():
            old = _as_number(weights.get(prop, 1.0))
            new = _as_number(new_weight)
            if old is None or new is None:
                continue
            if old <= 0:
                if new > 0:
                    reasons.append(f"{prop} weight re-enabled from {old}")
                continue
            if new <= 0:
                reasons.append(f"{prop} weight zeroed (was {old})")
            else:
                factor = max(new / old, old / new)
                if factor > WEIGHT_CHANGE_FACTOR:
                    reasons.append(
                        f"{prop} weight changes by {factor:.1f}x "
                        f"(> {WEIGHT_CHANGE_FACTOR:g}x)"
                    )

        for prop, shape in _as_mapping(tool_input.get("scale_spec")).items():
            if shape:
                keys = sorted(shape) if isinstance(shape, dict) else shape
                reasons.append(f"{prop} scaling shape redefined ({keys})")

    if tool_name in ("add_constraint", "prune_population") and population_size:
        fraction = would_prune / population_size
        if fraction > CONSTRAINT_PRUNE_FRACTION:
            reasons.append(
                f"affects {fraction:.0%} of the population "
                f"(> {CONSTRAINT_PRUNE_FRACTION:.0%})"
            )

    if recurring_motifs and tool_name in ("add_constraint", "prune_population"):
        reasons.append(
            f"adjudicates a recurring motif ({', '.join(recurring_motifs[:3])})"
        )

    return StakesVerdict(high=bool(reasons), reasons=reasons)


WORKER_SCHEMA = {
    "type": "object",
    "properties": {
        "flagged": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "reason": {"type": "string"},
                    "action": {"type": "string", "enum": ["drop", "mutate", "keep"]},
                    "motif": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["id", "reason", "action"],
            },
        },
        "summary": {"type": "string"},
        "concern": {"type": "string"},
    },
    "required": ["flagged", "summary"],
}
