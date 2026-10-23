"Execute supervisor tool calls against a population port."

import contextlib
import io
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from agentic_ga.agent.budget import canonical
from agentic_ga.agent.digest import Digest
from agentic_ga.ga.port import (
    ACTION_ESCALATE,
    ACTION_NOTE,
    ACTION_STOP,
    ConfigPatch,
    PopulationPort,
    ORIGIN_LLM_CROSSOVER,
    ORIGIN_LLM_MUTATION,
)
from .schemas import (
    MAX_ESCALATIONS_PER_ROUND,
    MAX_ESCALATIONS_PER_RUN,
    READ_ONLY_TOOLS,
    StakesVerdict,
    classify_stakes,
)

_RDKIT_TIMESTAMP = re.compile(r"^\[\d\d:\d\d:\d\d\]\s*")


@contextlib.contextmanager
def _rdkit_parse_log():
    "Capture RDKit's own parse diagnostics for the parses done inside the block."
    from rdkit import RDLogger, rdBase

    buffer = io.StringIO()
    rdBase.LogToPythonStderr()
    RDLogger.EnableLog("rdApp.error")
    try:
        with contextlib.redirect_stderr(buffer):
            yield buffer
    finally:
        RDLogger.DisableLog("rdApp.*")
        rdBase.LogToCppStreams()


def _parse_pattern(pattern: str):
    "Parse as SMARTS, then SMILES. Returns (query, reason) with exactly one of them set."
    from rdkit import Chem

    with _rdkit_parse_log() as log:
        query = Chem.MolFromSmarts(pattern) or Chem.MolFromSmiles(pattern)
    if query is not None:
        return query, None

    seen, messages = set(), []
    for line in log.getvalue().splitlines():
        line = _RDKIT_TIMESTAMP.sub("", line).strip()

        if line and line not in seen and line.startswith("SMARTS Parse Error"):
            seen.add(line)
            messages.append(line)
    return None, "; ".join(messages)[:300]


@dataclass
class DispatchOutcome:
    "One executed tool call."

    tool: str
    ok: bool
    result: str
    high_stakes: bool = False
    stakes_reasons: List[str] = field(default_factory=list)
    escalated: bool = False
    stop: bool = False

    refused: bool = False


class Dispatcher:
    def __init__(
        self,
        port: PopulationPort,
        expert=None,
        trace=None,
        max_escalations: int = MAX_ESCALATIONS_PER_RUN,
        blocked_tools: Sequence[str] = (),
    ):
        self.port = port
        self.expert = expert
        self.trace = trace
        self.max_escalations = max_escalations

        self.blocked_tools = set(blocked_tools)
        self.escalations_used = 0
        self.escalations_this_round = 0
        self.unescalated_high_stakes = 0
        self.escalated_this_round = False
        self.calls: List[DispatchOutcome] = []
        self.stop_reason: Optional[str] = None
        self.recurring_motifs: List[str] = []

        self._digest: Optional[Digest] = None

    def start_round(self, digest: Digest, recurring_motifs: Sequence[str] = ()) -> None:
        self._digest = digest
        self.escalations_this_round = 0
        self.escalated_this_round = False
        self.recurring_motifs = list(recurring_motifs)

    def _current_weights(self) -> Dict[str, float]:
        config = self.port.get_scoring_config()
        return {
            c["prop"]: float(c.get("weight", 1.0))
            for c in config.get("manual_scoring_components", [])
        }

    def _matches_in_population(self, pattern: str) -> int:
        "Return the fraction of the current population matching a SMARTS pattern."
        from rdkit import Chem

        query = Chem.MolFromSmarts(pattern) or Chem.MolFromSmiles(pattern)
        if query is None:
            return 0
        hits = 0
        for molecule in self.port.get_population():
            mol = Chem.MolFromSmiles(molecule.smiles)
            if mol is not None and mol.HasSubstructMatch(query):
                hits += 1
        return hits

    def dispatch(self, tool_name: str, tool_input: Dict[str, Any]) -> DispatchOutcome:
        handler: Optional[Callable[[Dict[str, Any]], DispatchOutcome]] = getattr(
            self, f"_do_{tool_name}", None
        )
        if handler is None:
            outcome = DispatchOutcome(tool_name, False, f"unknown tool {tool_name!r}")
            self._record(outcome, tool_input)
            return outcome

        if tool_name in self.blocked_tools:
            outcome = DispatchOutcome(
                tool_name,
                False,
                f"{tool_name} is not available in this campaign; the scoring function is fixed. "
                f"Steer the population instead.",
                refused=True,
            )
            self._record(outcome, tool_input)
            return outcome

        try:
            population_size = len(self.port.get_population())
            requested = tool_input.get("smiles")
            would_prune = 0
            if tool_name == "prune_population":
                would_prune = (
                    len(requested) if isinstance(requested, (list, tuple)) else 0
                )
            elif tool_name == "add_constraint" and tool_input.get("unwanted"):
                pattern = tool_input.get("pattern")
                would_prune = (
                    self._matches_in_population(pattern)
                    if isinstance(pattern, str)
                    else 0
                )

            stakes = classify_stakes(
                tool_name,
                tool_input,
                current_weights=self._current_weights(),
                population_size=population_size,
                would_prune=would_prune,
                recurring_motifs=self.recurring_motifs,
            )
        except Exception as exc:
            stakes = StakesVerdict(
                high=False, reasons=[f"stakes not assessable: {exc.__class__.__name__}"]
            )

        try:
            outcome = handler(tool_input)
        except Exception as exc:
            outcome = DispatchOutcome(
                tool_name, False, f"error: {exc.__class__.__name__}: {exc}"
            )

        outcome.high_stakes = stakes.high
        outcome.stakes_reasons = stakes.reasons
        if (
            stakes.high
            and tool_name not in READ_ONLY_TOOLS
            and not self.escalated_this_round
        ):

            self.unescalated_high_stakes += 1

        self._record(outcome, tool_input)
        return outcome

    def _record(self, outcome: DispatchOutcome, tool_input: Dict[str, Any]) -> None:
        self.calls.append(outcome)
        if self.trace is not None:
            self.trace.event(
                "tool_call",
                tool=outcome.tool,
                input=tool_input,
                ok=outcome.ok,
                result=outcome.result[:2000],
                high_stakes=outcome.high_stakes,
                stakes_reasons=outcome.stakes_reasons,
                escalated=outcome.escalated,
                refused=outcome.refused,
            )

    def _do_inspect_population(self, args: Dict[str, Any]) -> DispatchOutcome:
        if self._digest is None:
            return DispatchOutcome("inspect_population", False, "no digest available")
        similar_to = args.get("similar_to")
        text = self._digest.query(
            order_by=args.get("order_by", "score"),
            ascending=bool(args.get("ascending", False)),
            scaffold=args.get("scaffold"),
            has_alert=args.get("has_alert"),
            limit=int(args.get("limit", 20) or 20),
            similar_to=similar_to if isinstance(similar_to, str) else None,
        )
        return DispatchOutcome("inspect_population", True, text)

    def _do_adjust_objective(self, args: Dict[str, Any]) -> DispatchOutcome:

        weights_arg = args.get("weights") or {}
        scale_arg = args.get("scale_spec") or {}
        for name, value in (("weights", weights_arg), ("scale_spec", scale_arg)):
            if not isinstance(value, dict):
                return DispatchOutcome(
                    "adjust_objective",
                    False,
                    f"{name} must be an object mapping property name to value, not "
                    f"{type(value).__name__}; nothing changed. Call adjust_objective again with "
                    f'{name} as an object, e.g. {{"BDE": 2.0}}',
                )
        try:
            numeric = {k: float(v) for k, v in weights_arg.items()}
        except (TypeError, ValueError):
            return DispatchOutcome(
                "adjust_objective",
                False,
                "every weight must be a number; nothing changed. Call adjust_objective again "
                'with numeric weights, e.g. {"BDE": 2.0}',
            )

        patch = ConfigPatch(weights=numeric, scale_spec=dict(scale_arg))
        if patch.is_empty():
            return DispatchOutcome(
                "adjust_objective",
                False,
                "no weights or scale_spec given; nothing changed",
            )
        self.port.update_scoring_config(patch)
        weights = self._current_weights()
        return DispatchOutcome(
            "adjust_objective",
            True,
            "objective updated; population re-scored at no budget cost. "
            "weights now "
            + ", ".join(f"{k}={v:g}" for k, v in sorted(weights.items())),
        )

    def _do_add_constraint(self, args: Dict[str, Any]) -> DispatchOutcome:
        pattern = args.get("pattern") or ""

        if not isinstance(pattern, str) or not pattern.strip():
            return DispatchOutcome(
                "add_constraint", False, "no pattern given; not applied"
            )

        query, reason = _parse_pattern(pattern)
        if query is None:
            detail = f" ({reason})" if reason else ""
            return DispatchOutcome(
                "add_constraint",
                False,
                f"{pattern!r} is not a valid SMARTS or SMILES{detail}; not applied. "
                "Correct the pattern and call add_constraint again",
            )

        entry = {"pattern": pattern, "weight": str(args.get("weight", "0"))}
        config = self.port.get_scoring_config()
        key = (
            "unwanted_substructures" if args.get("unwanted") else "wanted_substructures"
        )
        existing = list(config.get(key) or [])
        existing.append(entry)
        patch = ConfigPatch(**{key: existing})
        self.port.update_scoring_config(patch)

        hits = self._matches_in_population(pattern)
        return DispatchOutcome(
            "add_constraint",
            True,
            f"constraint applied to {key.split('_')[0]} list; matches "
            f"{hits} of {len(self.port.get_population())} current molecules",
        )

    def _do_prune_population(self, args: Dict[str, Any]) -> DispatchOutcome:
        smiles = list(args.get("smiles") or [])
        if not smiles:
            return DispatchOutcome("prune_population", False, "no SMILES given")

        population = [m.smiles for m in self.port.get_population()]
        targets = {canonical(s) or s for s in smiles}
        matched = [s for s in population if s in targets]

        removed = self.port.delete_molecules(smiles, reason=args.get("rationale", ""))
        remaining = len(self.port.get_population())
        if removed:
            return DispatchOutcome(
                "prune_population",
                True,
                f"removed {removed} of {len(smiles)} requested; "
                f"{remaining} molecules remain",
            )

        if population and len(matched) == len(population):
            why = (
                "refused: that is every molecule in the population, and a GA cannot search "
                "an empty one; prune a subset instead"
            )
        else:
            why = (
                "none of those SMILES are in the population; use the exact values from the "
                "digest or inspect_population prints them, then call prune_population again"
            )
        return DispatchOutcome(
            "prune_population",
            False,
            f"removed 0 of {len(smiles)} requested; "
            f"{remaining} molecules remain ({why})",
        )

    def _do_request_llm_edit(self, args: Dict[str, Any]) -> DispatchOutcome:
        parents = list(args.get("smiles") or [])
        kind = args.get("kind", "mutation")
        n = max(1, min(int(args.get("n", 5) or 5), 5))
        instruction = args.get("instruction", "")

        if kind == "crossover":
            if len(parents) < 2:
                return DispatchOutcome(
                    "request_llm_edit", False, "crossover needs two parent SMILES"
                )
            children = self.port.crossover_llm(parents[0], parents[1], instruction, n)
            origin = ORIGIN_LLM_CROSSOVER
        else:
            if not parents:
                return DispatchOutcome(
                    "request_llm_edit", False, "mutation needs a parent SMILES"
                )
            children = self.port.mutate_llm(parents[0], instruction, n)
            origin = ORIGIN_LLM_MUTATION

        if not children:
            return DispatchOutcome(
                "request_llm_edit", True, "the operator returned no valid molecules"
            )
        added = self.port.add_molecules([c.smiles for c in children], origin=origin)
        lines = [
            f"{c.smiles} score {c.score:.3f}"
            for c in children[:5]
            if c.score is not None
        ]
        return DispatchOutcome(
            "request_llm_edit",
            True,
            f"{len(children)} proposals scored, {len(added)} inserted: "
            + "; ".join(lines),
        )

    def _do_ask_expert(self, args: Dict[str, Any]) -> DispatchOutcome:
        if self.expert is None:
            return DispatchOutcome(
                "ask_expert",
                False,
                "no expert is available in this configuration; decide yourself",
                refused=True,
            )
        if self.escalations_this_round >= MAX_ESCALATIONS_PER_ROUND:
            return DispatchOutcome(
                "ask_expert",
                False,
                "you have already asked the chemist this round; decide yourself",
                refused=True,
            )
        if self.escalations_used >= self.max_escalations:
            return DispatchOutcome(
                "ask_expert",
                False,
                f"the campaign's {self.max_escalations} expert queries are "
                f"spent; decide yourself from here on",
                refused=True,
            )

        options = list(args.get("options") or [])
        if not 2 <= len(options) <= 4:
            return DispatchOutcome(
                "ask_expert",
                False,
                "the question must offer between 2 and 4 closed options",
            )

        answer = self.expert.answer(
            question=args.get("question", ""),
            options=options,
            context_smiles=list(args.get("context_smiles") or [])[:5],
            why=args.get("why", ""),
            round_index=getattr(self.trace, "round", 0),
        )
        self.escalations_used += 1
        self.escalations_this_round += 1
        self.escalated_this_round = True

        self.port.log_action(
            ACTION_ESCALATE,
            {
                "question": args.get("question"),
                "options": options,
                "answer": answer.option,
                "kind": answer.kind,
            },
        )
        remaining = self.max_escalations - self.escalations_used
        return DispatchOutcome(
            "ask_expert",
            True,
            f"chemist's answer: {answer.option}\nreasoning: {answer.rationale}\n"
            f"source: {answer.citation}\n({remaining} expert queries left)",
            escalated=True,
        )

    def _do_note(self, args: Dict[str, Any]) -> DispatchOutcome:
        self.port.log_action(
            ACTION_NOTE,
            {"assessment": args.get("assessment"), "plan": args.get("plan")},
        )
        return DispatchOutcome("note", True, "recorded")

    def _do_stop_campaign(self, args: Dict[str, Any]) -> DispatchOutcome:
        self.stop_reason = args.get("reason", "agent requested stop")
        self.port.log_action(ACTION_STOP, {"reason": self.stop_reason})
        return DispatchOutcome(
            "stop_campaign", True, f"campaign will stop: {self.stop_reason}", stop=True
        )
