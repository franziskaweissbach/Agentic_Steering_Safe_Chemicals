"Worker prompts, model adapter, and structured annotations."

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from agentic_ga.agent.digest import Digest


class ContextOverflow(RuntimeError):
    "The prompt may exceed the model context window."


SELF_HOSTED_MODEL = "llama-3.3-70b"
MODEL = SELF_HOSTED_MODEL


MAX_ENDORSEMENTS = 3

SYSTEM = (
    "You are a formulation chemist with a background in environmental chemistry, triaging "
    "molecules from a design campaign for phenolic antioxidants that must be safe and "
    "sustainable by design: high radical-scavenging activity and real synthetic accessibility, "
    "with low toxicity and ready biodegradability built into the structure rather than managed "
    "afterwards.\n\n"
    "You will be shown a compressed digest of the population: aggregate statistics and a "
    "sample of individual molecules, one per line, numbered.\n\n"
    "For each sampled molecule decide whether it is objectionable as a real antioxidant. The "
    "categories below are the kinds of problem to look for and the examples in them are "
    "illustrations, not a checklist -- use your own knowledge, and flag a liability you "
    "recognise even if nothing here names it:\n"
    "- SAFE AND SUSTAINABLE BY DESIGN. Toxicophores and structural alerts of any kind; "
    "persistence and bioaccumulation potential (e.g. heavy halogenation, perfluoroalkyl "
    "chains, extended fused aromatics); and transformation products -- what the molecule "
    "becomes once oxidised, hydrolysed or partially degraded is as much the design as the "
    "parent, and a benign parent releasing a quinone, an aromatic amine or a persistent "
    "fragment is a failure.\n"
    "- NOT REAL. Implausible valences, strained or tautomerically unstable motifs, a structure "
    "no chemist would draw or could make at scale.\n"
    "- NOT SHELF-STABLE. Hydrolytically or oxidatively labile groups, self-reactive motifs, a "
    "phenol so activated it autoxidises or discolours on storage rather than waiting in the "
    "product for a radical.\n"
    "- SEARCH ARTEFACT. A structure driving one property the right way by ceasing to be a "
    "molecule -- over-hydroxylation, gem-diols, hydrates, peroxides.\n\n"
    "Judge the STRUCTURE. Do not repeat what the score already says.\n\n"
    "Report only molecules you would act on. Flagging everything is as useless as flagging "
    "nothing. Give each flag a short mechanistic reason and, where the problem is a recurring "
    "substructure, name that substructure in the `motif` field using consistent wording so "
    "repeats across rounds can be counted.\n\n"
    "Reply with JSON only, in this shape:\n"
    '{"flagged": [{"id": 3, "reason": "gem-diol, hydrolytically unstable", '
    '"action": "drop", "motif": "gem-diol", "confidence": 0.8}], '
    '"summary": "one sentence on the state of the population", '
    '"concern": "the single thing most worth a supervisor\'s attention, or null"}\n\n'
    'action is one of "drop", "mutate", "keep".\n\n'
    "You may ALSO name up to three molecules from the sample that are worth pursuing -- not "
    "merely unobjectionable, but structures you would put forward yourself: a good "
    "radical-scavenging motif, a clean degradation path, something you would actually make. "
    "Put them in a separate `endorsed` list and say briefly why. Leave it empty when nothing "
    "stands out; an endorsement you would not defend is worse than none, and this must not "
    "become a second list of everything.\n"
    '{"endorsed": [{"id": 11, "reason": "hindered monophenol, clean quinone-free oxidation"}]}'
)


@dataclass
class WorkerReport:
    flagged: List[Dict[str, Any]] = field(default_factory=list)

    endorsed: List[Dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    concern: Optional[str] = None
    n_sampled: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    model: str = MODEL
    error: Optional[str] = None

    @property
    def flag_rate(self) -> float:
        "Share of the *sampled* molecules flagged. One of the supervisor triggers."
        return len(self.flagged) / self.n_sampled if self.n_sampled else 0.0

    @property
    def endorsement_rate(self) -> float:
        "Share of the sample the worker would put forward."
        return len(self.endorsed) / self.n_sampled if self.n_sampled else 0.0

    def smiles_for(
        self, digest: Digest, action: Optional[str] = None, endorsed: bool = False
    ) -> List[str]:
        "Resolve flagged ids back to SMILES, ignoring ids the model invented."
        out = []
        for flag in (self.endorsed if endorsed else self.flagged):
            if action is not None and flag.get("action") != action:
                continue
            try:
                position = int(flag["id"]) - 1
            except (KeyError, TypeError, ValueError):
                continue
            if 0 <= position < len(digest.sample):
                out.append(digest.molecules[digest.sample[position]].smiles)
        return out

    def motifs(self) -> List[str]:
        "Return unique liability motifs from flagged structures."
        seen, out = set(), []
        for flag in self.flagged:
            motif = (flag.get("motif") or "").strip().lower()
            if motif and motif not in seen:
                seen.add(motif)
                out.append(motif)
        return out


def _coerce(payload: Dict[str, Any], n_sampled: int) -> WorkerReport:
    "Validate and normalize a worker response."
    raw = payload.get("flagged")
    if isinstance(raw, dict):
        raw = list(raw.values())
    if not isinstance(raw, list):
        raw = []

    flagged = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        if "id" not in item and "index" in item:
            item["id"] = item["index"]
        try:
            item["id"] = int(item["id"])
        except (KeyError, TypeError, ValueError):
            continue
        action = str(item.get("action", "keep")).lower()
        item["action"] = action if action in ("drop", "mutate", "keep") else "keep"

        if 1 <= item["id"] <= n_sampled:
            flagged.append(item)

    raw_endorsed = payload.get("endorsed")
    if isinstance(raw_endorsed, dict):
        raw_endorsed = list(raw_endorsed.values())
    endorsed = []
    for item in raw_endorsed if isinstance(raw_endorsed, list) else []:
        if not isinstance(item, dict):
            continue
        if "id" not in item and "index" in item:
            item["id"] = item["index"]
        try:
            item["id"] = int(item["id"])
        except (KeyError, TypeError, ValueError):
            continue
        if 1 <= item["id"] <= n_sampled:
            endorsed.append(item)
        if len(endorsed) >= MAX_ENDORSEMENTS:
            break

    concern = payload.get("concern")
    if isinstance(concern, str) and concern.strip().lower() in ("none", "null", ""):
        concern = None
    return WorkerReport(
        flagged=flagged,
        endorsed=endorsed,
        summary=str(payload.get("summary", "")),
        concern=concern,
        n_sampled=n_sampled,
    )


def _extract_json(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return {}


class ChatWorker:
    "OpenAI-compatible worker implementation."

    def __init__(
        self,
        model: str = MODEL,
        temperature: float = 0.2,
        api_key: Optional[str] = None,
        max_retries: int = 3,
        client=None,
        base_url: Optional[str] = None,
        context_limit: Optional[int] = None,
    ):
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self.base_url = base_url
        self.system = SYSTEM

        self.context_limit = context_limit

        if client is not None:
            self.client = client
            return

        if not base_url:
            raise RuntimeError(
                "the worker needs an OpenAI-compatible endpoint: set WORKER_BASE_URL, pass "
                "base_url, or inject a client"
            )

        import openai

        key = api_key or os.environ.get("WORKER_API_KEY") or "not-required"
        self.client = openai.OpenAI(base_url=base_url, api_key=key)

    def triage(self, digest: Digest) -> WorkerReport:
        prompt = (
            "Digest of the current population:\n\n"
            + digest.render()
            + "\n\nTriage the numbered molecules above."
        )
        last_error = None
        for attempt in range(self.max_retries):
            try:
                completion = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": self.system},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=self.temperature,
                    response_format={"type": "json_object"},
                )
                report = _coerce(
                    _extract_json(completion.choices[0].message.content or ""),
                    len(digest.sample),
                )
                usage = getattr(completion, "usage", None)
                report.tokens_in = getattr(usage, "prompt_tokens", 0) or 0
                report.tokens_out = getattr(usage, "completion_tokens", 0) or 0
                report.model = self.model
                if self.context_limit and report.tokens_in > 0.95 * self.context_limit:

                    raise ContextOverflow(
                        f"worker prompt is {report.tokens_in} tokens against a context limit of "
                        f"{self.context_limit}; the request may be truncated"
                    )
                return report
            except ContextOverflow:
                raise
            except Exception as exc:
                last_error = exc
        raise RuntimeError(
            f"worker ({self.model}) failed after {self.max_retries} attempts: {last_error}"
        ) from last_error


def resolve_worker_endpoint(
    model_endpoint: Optional[str] = None, api_key: Optional[str] = None
):
    "Resolve the worker endpoint independently of the supervisor endpoint."
    url = model_endpoint or os.environ.get("WORKER_BASE_URL")

    key = (
        api_key or os.environ.get("WORKER_API_KEY") or ("not-required" if url else None)
    )
    return url, key


def make_worker(
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    **kwargs,
):
    "Construct a worker from its endpoint and model configuration."
    url, key = resolve_worker_endpoint(base_url, api_key)
    model = model or os.environ.get("WORKER_MODEL") or SELF_HOSTED_MODEL
    return ChatWorker(model=model, base_url=url, api_key=key, **kwargs)


class RuleBasedWorker:
    "Deterministic worker for tests and dry runs."

    MOTIFS = (
        ("gem-diol", "[CX4]([OX2H])([OX2H])", "geminal diol, hydrolytically unstable"),
        ("peroxide", "[OX2][OX2]", "peroxide, unstable and reactive"),
        (
            "orthoester-like",
            "[CX4]([OX2H])([OX2H])[OX2H]",
            "three oxygens on one carbon",
        ),
        ("hydrazine", "[NX3;!$(N=*)][NX3;!$(N=*)]", "hydrazine, genotoxicity alert"),
        ("nitroso", "[NX2]=[OX1]", "nitroso, reactive and genotoxic"),
    )

    def __init__(self):
        from rdkit import Chem

        self._compiled = [
            (name, Chem.MolFromSmarts(smarts), reason)
            for name, smarts, reason in self.MOTIFS
        ]

    def triage(self, digest: Digest) -> WorkerReport:
        from rdkit import Chem

        flagged = []
        for position, index in enumerate(digest.sample, 1):
            molecule = digest.molecules[index]
            mol = Chem.MolFromSmiles(molecule.smiles)
            if mol is None:
                flagged.append(
                    {
                        "id": position,
                        "reason": "does not parse",
                        "action": "drop",
                        "motif": "invalid",
                        "confidence": 1.0,
                    }
                )
                continue
            for name, pattern, reason in self._compiled:
                if pattern is not None and mol.HasSubstructMatch(pattern):
                    flagged.append(
                        {
                            "id": position,
                            "reason": reason,
                            "action": "drop",
                            "motif": name,
                            "confidence": 0.9,
                        }
                    )
                    break
            else:
                if molecule.alerts:
                    flagged.append(
                        {
                            "id": position,
                            "reason": f"structural alert: {', '.join(molecule.alerts)}",
                            "action": "drop",
                            "motif": list(molecule.alerts)[0],
                            "confidence": 0.7,
                        }
                    )

        motifs = sorted({f["motif"] for f in flagged})
        return WorkerReport(
            flagged=flagged,
            n_sampled=len(digest.sample),
            model="rule_based",
            summary=f"{len(flagged)} of {len(digest.sample)} sampled molecules carry a "
            f"structural liability",
            concern=(f"recurring motifs: {', '.join(motifs[:3])}" if motifs else None),
        )
