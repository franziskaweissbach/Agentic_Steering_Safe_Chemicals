"Human-escalation records and deterministic fallback decisions."

import hashlib
import json
import pathlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ALERT_LOOKUP = "alert_lookup"
JUDGMENT = "judgment"


STANCES = ("reject", "restrict", "investigate", "accept")


STANCE_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "reject": (
        "remove",
        "delete",
        "drop",
        "prune",
        "exclude",
        "reject",
        "discard",
        "eliminate",
        "forbid",
        "ban",
        "disallow",
        "penalise",
        "penalize",
        "no,",
    ),
    "restrict": (
        "restrict",
        "limit",
        "cap",
        "downweight",
        "down-weight",
        "reduce",
        "discourage",
        "constrain",
        "narrow",
        "tighten",
        "lower",
    ),
    "investigate": (
        "investigate",
        "flag",
        "monitor",
        "watch",
        "review",
        "defer",
        "wait",
        "gather",
        "more data",
        "unclear",
        "escalate",
        "ask",
    ),
    "accept": (
        "keep",
        "retain",
        "accept",
        "allow",
        "proceed",
        "continue",
        "reward",
        "encourage",
        "upweight",
        "up-weight",
        "increase",
        "raise",
        "yes,",
        "no change",
        "leave",
        "unchanged",
    ),
}


TOPIC_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "toxicity": (
        "toxic",
        "alert",
        "hazard",
        "genotox",
        "mutagen",
        "carcinogen",
        "aquatic",
        "safety",
        "liability",
        "electrophil",
        "reactive",
    ),
    "objective": (
        "weight",
        "objective",
        "scoring",
        "reweight",
        "score function",
        "emphasis",
        "trade-off",
        "tradeoff",
        "prioritise",
        "prioritize",
    ),
    "population": (
        "prune",
        "remove",
        "population",
        "delete",
        "scaffold",
        "diversity",
        "converge",
        "collapse",
        "dominat",
    ),
    "stop": ("stop", "terminate", "halt", "end the", "converged", "budget"),
}


@dataclass
class Evidence:
    "What the KB found. Every field is machine-derived, none is model-generated."

    alerts: List[Dict[str, str]] = field(default_factory=list)
    topic: str = "general"
    matched_smiles: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def has_alerts(self) -> bool:
        return bool(self.alerts)

    def citation(self) -> str:
        if not self.alerts:
            return "no structural alert in the curated aquatic-toxicity or genotoxicity set"
        from agentic_ga.oracle.alerts import citations

        sources = citations()
        parts = []
        for alert in self.alerts[:3]:
            source = sources.get(
                alert.get("source", ""), alert.get("source", "unknown")
            )
            parts.append(f"{alert['name']} [{alert['endpoint']}]: {source}")
        return "; ".join(parts)


class KnowledgeBase:
    "Frozen alert set plus the property bands a chemist would apply by eye."

    RULES_OF_THUMB = {
        "BDE": (
            70.0,
            95.0,
            "phenolic O-H BDE outside ~70-95 kcal/mol is a poor "
            "chain-breaking antioxidant",
        ),
        "LogKow": (
            None,
            4.5,
            "log Kow >= 4.5 is the REACH bioaccumulation screening threshold",
        ),
        "SAScore": (None, 6.0, "SAScore > 6 is not practically synthesisable"),
        "Prob RB": (
            0.2,
            None,
            "below ~0.2 the molecule is not plausibly readily biodegradable",
        ),
    }

    def __init__(
        self,
        alerts_path: Optional[pathlib.Path] = None,
        endpoints: Sequence[str] = (
            "aquatic_toxicity",
            "genotoxicity",
            "glaxo_reactive",
            "un_bretherick",
        ),
    ):
        import json

        from agentic_ga.oracle.alerts import ALERTS_FILE

        path = alerts_path or ALERTS_FILE
        frozen = json.loads(path.read_text())
        self.hash = frozen.get("hash", "")
        self.alerts = [a for a in frozen["alerts"] if a["endpoint"] in endpoints]
        self._compiled = [(a, Chem.MolFromSmarts(a["pattern"])) for a in self.alerts]
        self._compiled = [(a, p) for a, p in self._compiled if p is not None]

    def match(
        self, smiles_list: Sequence[str]
    ) -> Tuple[List[Dict[str, str]], List[str]]:
        found: List[Dict[str, str]] = []
        matched: List[str] = []
        seen = set()
        for smiles in smiles_list:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            for alert, pattern in self._compiled:
                if mol.HasSubstructMatch(pattern):
                    if smiles not in matched:
                        matched.append(smiles)
                    key = (alert["name"], alert["endpoint"])
                    if key not in seen:
                        seen.add(key)
                        found.append(
                            {
                                k: alert.get(k, "")
                                for k in (
                                    "name",
                                    "endpoint",
                                    "source",
                                    "mechanism",
                                    "pattern",
                                )
                            }
                        )
        return found, matched

    def rules_of_thumb_violated(self, properties: Dict[str, float]) -> List[str]:
        notes = []
        for prop, (low, high, text) in self.RULES_OF_THUMB.items():
            value = properties.get(prop)
            if value is None:
                continue
            value = float(value)
            if (low is not None and value < low) or (
                high is not None and value >= high
            ):
                notes.append(f"{prop}={value:.2f}: {text}")
        return notes


def detect_topic(question: str, why: str = "") -> str:
    "Which rule family applies. Ties break in `TOPIC_KEYWORDS` order."
    text = f"{question} {why}".lower()
    for topic, keywords in TOPIC_KEYWORDS.items():
        if any(keyword in text for keyword in keywords):
            return topic
    return "general"


def option_stances(options: Sequence[str]) -> List[Optional[str]]:
    "Map each option's text onto a stance, or None when it expresses none."
    out: List[Optional[str]] = []
    for option in options:
        text = option.lower()
        best: Optional[str] = None
        best_position = len(STANCES)
        for stance in STANCES:
            if any(keyword in text for keyword in STANCE_KEYWORDS[stance]):
                position = STANCES.index(stance)
                if position < best_position:
                    best, best_position = stance, position
        out.append(best)
    return out


def choose(
    question: str, options: Sequence[str], evidence: Evidence, why: str = ""
) -> Tuple[int, str, str]:
    "Pick an option index. Returns (index, kind, rule name)."
    stances = option_stances(options)

    if evidence.has_alerts:
        wanted, kind, rule = "reject", ALERT_LOOKUP, "structural_alert_present"
    elif evidence.notes:
        wanted, kind, rule = "restrict", JUDGMENT, "rule_of_thumb_violation"
    elif evidence.topic == "population":
        wanted, kind, rule = "restrict", JUDGMENT, "population_topic_default"
    elif evidence.topic == "objective":
        wanted, kind, rule = "restrict", JUDGMENT, "objective_topic_default"
    elif evidence.topic == "stop":
        wanted, kind, rule = "accept", JUDGMENT, "stop_topic_default"
    else:
        wanted, kind, rule = "accept", JUDGMENT, "no_evidence_default"

    if wanted in stances:
        return stances.index(wanted), kind, rule

    order = STANCES[STANCES.index(wanted) :] + STANCES[: STANCES.index(wanted)][::-1]
    for stance in order:
        if stance in stances:
            return stances.index(stance), kind, f"{rule}+nearest({stance})"

    return 0, kind, f"{rule}+unparseable_options"


def template_rationale(evidence: Evidence, option: str, rule: str) -> str:
    "The fallback rendering. Used verbatim when no LLM is configured or it fails."
    if evidence.has_alerts:
        names = ", ".join(a["name"] for a in evidence.alerts[:3])
        return (
            f"The molecules in question carry {names}, which is a recognised structural "
            f"alert, so {option.lower()} is the right call."
        )
    if evidence.notes:
        return (
            f"On the property side, {evidence.notes[0]} That points to {option.lower()} "
            f"because the evidence supports changing the current search."
        )
    if rule.startswith("population_topic"):
        return (
            f"There is no toxicological objection to these structures, but the population "
            f"is narrowing, so {option.lower()} keeps the search open."
        )
    if rule.startswith("objective_topic"):
        return (
            f"Nothing here is a safety problem; this is a balance question, and "
            f"{option.lower()} is the measured adjustment."
        )
    return (
        f"Nothing in the curated alert set or the usual property ranges argues against "
        f"these molecules, so {option.lower()}."
    )


def judge(
    question: str,
    options: Sequence[str],
    context_smiles: Sequence[str],
    why: str,
    kb: KnowledgeBase,
    properties: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    "Select an option from deterministic evidence and rules."
    alerts, matched = kb.match(context_smiles)
    notes: List[str] = []
    for smiles in context_smiles:
        values = (properties or {}).get(smiles)
        if values:
            notes.extend(kb.rules_of_thumb_violated(values))

    evidence = Evidence(
        alerts=alerts,
        topic=detect_topic(question, why),
        matched_smiles=matched,
        notes=notes,
    )
    index, kind, rule = choose(question, options, evidence, why)
    return {
        "index": index,
        "option": options[index] if options else "",
        "kind": kind,
        "rule": rule,
        "evidence": evidence,
    }


@dataclass
class ExpertAnswer:
    option: str
    rationale: str
    citation: str
    kind: str
    rule: str = ""
    source: str = "kb_oracle"
    query_id: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)


def query_id(
    round_index: int,
    question: str,
    options: Sequence[str],
    context_smiles: Sequence[str],
) -> str:
    "Stable identity for one escalation, independent of wording order."
    payload = json.dumps(
        {
            "round": round_index,
            "question": question.strip(),
            "options": sorted(o.strip() for o in options),
            "context": sorted(context_smiles),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class HumanQueue:
    "Records every escalation to JSONL, in the shape the `/expert` page and the replay read."

    def __init__(self, path: Optional[pathlib.Path] = None, append: bool = False):
        self.path = pathlib.Path(path) if path else None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if not append:

                self.path.write_text("")
        self.records: List[Dict[str, Any]] = []

    def record(self, **fields: Any) -> None:
        self.records.append(fields)
        if self.path is not None:
            with self.path.open("a") as handle:
                handle.write(json.dumps(fields, default=str) + "\n")

    @staticmethod
    def load_answers(path: pathlib.Path) -> Dict[str, str]:
        "Read JSONL records containing `query_id` and `option`."
        answers: Dict[str, str] = {}
        with pathlib.Path(path).open() as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if record.get("query_id") and record.get("option"):
                    answers[record["query_id"]] = record["option"]
        return answers


class KBOracleExpert:
    "Deterministic judgment, optional LLM rendering."

    def __init__(
        self,
        kb: Optional[KnowledgeBase] = None,
        renderer=None,
        queue: Optional[HumanQueue] = None,
        properties: Optional[Dict[str, Dict[str, float]]] = None,
    ):
        self.kb = kb or KnowledgeBase()
        self.renderer = renderer
        self.queue = queue or HumanQueue()
        self.properties = properties if properties is not None else {}
        self.answered: List[ExpertAnswer] = []

    def _render(self, question: str, option: str, evidence, rule: str) -> str:
        fallback = template_rationale(evidence, option, rule)
        if self.renderer is None:
            return fallback

        alert_text = (
            ", ".join(f"{a['name']} ({a['mechanism']})" for a in evidence.alerts)
            or "none"
        )
        prompt = (
            "You are a chemist with expertise in antioxidant design, formulation and "
            "environmental fate, advising on a campaign for antioxidants that must be safe and "
            "sustainable by design. A decision has already been made; write the one- or "
            "two-sentence justification a chemist would give for it. Do not hedge, do not offer "
            "alternatives, do not add caveats beyond the evidence given.\n\n"
            f"QUESTION: {question}\n"
            f"DECISION: {option}\n"
            f"STRUCTURAL ALERTS FOUND: {alert_text}\n"
            f"PROPERTY NOTES: {'; '.join(evidence.notes) or 'none'}\n"
        )
        try:
            rendered = self.renderer(prompt)
        except Exception:
            rendered = None
        return (rendered or "").strip() or fallback

    def answer(
        self,
        question: str,
        options: Sequence[str],
        context_smiles: Sequence[str] = (),
        why: str = "",
        round_index: int = 0,
    ) -> ExpertAnswer:
        verdict = judge(
            question, options, context_smiles, why, self.kb, self.properties
        )
        evidence = verdict["evidence"]
        qid = query_id(round_index, question, options, context_smiles)

        answer = ExpertAnswer(
            option=verdict["option"],
            rationale=self._render(
                question, verdict["option"], evidence, verdict["rule"]
            ),
            citation=evidence.citation(),
            kind=verdict["kind"],
            rule=verdict["rule"],
            query_id=qid,
            evidence={
                "alerts": evidence.alerts,
                "topic": evidence.topic,
                "matched_smiles": evidence.matched_smiles,
                "notes": evidence.notes,
            },
        )
        self.answered.append(answer)
        self.queue.record(
            query_id=qid,
            round=round_index,
            question=question,
            options=list(options),
            context_smiles=list(context_smiles),
            why=why,
            oracle_option=answer.option,
            kind=answer.kind,
            rule=answer.rule,
            citation=answer.citation,
            alerts=evidence.alerts,
            kb_hash=self.kb.hash,
        )
        return answer


class TimeoutFallbackExpert:
    "Wraps an expert so a stalled answer degrades to the most conservative option."

    def __init__(self, inner, timeout_seconds: float = 0.0):
        self.inner = inner
        self.timeout_seconds = timeout_seconds
        self.fallbacks = 0

    def answer(
        self,
        question: str,
        options: Sequence[str],
        context_smiles: Sequence[str] = (),
        why: str = "",
        round_index: int = 0,
    ) -> ExpertAnswer:
        try:
            return self.inner.answer(
                question, options, context_smiles, why, round_index
            )
        except Exception as exc:
            self.fallbacks += 1
            stances = option_stances(options)
            index = 0
            for stance in STANCES:
                if stance in stances:
                    index = stances.index(stance)
                    break
            return ExpertAnswer(
                option=list(options)[index] if options else "",
                rationale=f"No answer was received ({exc.__class__.__name__}); "
                f"defaulted to the most conservative option.",
                citation="timeout fallback, no expert input",
                kind=JUDGMENT,
                rule="timeout_fallback",
                source="timeout_fallback",
                query_id=query_id(round_index, question, options, context_smiles),
            )
