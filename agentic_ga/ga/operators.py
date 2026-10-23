"Graph-GA and LLM molecular offspring operators."

import json
import os
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

MODEL = "llama-3.3-70b"


MOLLEO_MUTATION_RATE = 0.067


def _describe_shape(shape: Dict[str, Any]) -> str:
    "One scaling shape, as a direction a chemist can act on."
    kind = shape.get("kind", "gaussian")
    try:
        if kind == "gaussian":
            sigma = float(shape.get("sigma", 1.0)) or 1.0
            return f"target {float(shape['target']):g} (+/- about {sigma:g})"
        low, high = float(shape["low"]), float(shape["high"])
    except (KeyError, TypeError, ValueError):
        return ""
    if kind == "ramp_up":
        return (
            f"higher is better (no credit at or below {low:g}, full credit at {high:g})"
        )
    if kind == "ramp_down":
        return f"lower is better (full credit at or below {low:g}, none at or above {high:g})"
    return ""


def _describe_objective(config: Dict[str, Any]) -> str:
    "The objective, described in the words a chemist would see in a design interface."
    parts: List[str] = []
    components = config.get("manual_scoring_components", [])
    spec = config.get("scale_spec") or {}
    scaled = config.get("score_mode") == "scaled"

    if components:
        rules = []
        for component in components:
            prop = component["prop"]
            weight = component.get("weight", 1.0)
            shape = _describe_shape(spec[prop]) if scaled and prop in spec else ""
            direction = shape or f"{component.get('goal', 'maximize')} it"
            rules.append(f"{prop}: {direction}, weight {weight}")
        parts.append(
            "Built-in scorer -- each property below is mapped onto [0,1] by its own shape and "
            "the score is the weighted mean of those values, so a property is improved by "
            "moving it toward the stated target, not by making it larger: "
            + "; ".join(rules)
            + f". Require phenol = {config.get('require_phenol', True)}"
        )

    free_text = (config.get("score_description") or "").strip()
    if free_text:
        parts.append(f"Additional instructions for this campaign: {free_text}")

    return " ".join(parts) or "the project scoring criteria"


def _substructure_advice(config: Dict[str, Any]) -> str:
    advice = ""
    wanted = [
        s for s in config.get("wanted_substructures", []) or [] if s.get("pattern")
    ]
    unwanted = [
        s for s in config.get("unwanted_substructures", []) or [] if s.get("pattern")
    ]
    if wanted:
        advice += "\n- PREFER these substructures (SMARTS/SMILES): " + ", ".join(
            f"'{s['pattern']}'" for s in wanted
        )
    if unwanted:
        advice += "\n- AVOID these substructures (SMARTS/SMILES): " + ", ".join(
            f"'{s['pattern']}'" for s in unwanted
        )
    return advice


_DIVERSITY_REQUIREMENT = """- Make the set STRUCTURALLY DIVERSE. The molecules you return should not be minor
      variations on one idea: vary the ring systems and the core scaffold in addition to the
      substituents."""


def mutation_prompt(
    smiles: str,
    instruction: str,
    n: int,
    config: Dict[str, Any],
    diversity: bool = False,
) -> str:

    diversity_block = f"\n    {_DIVERSITY_REQUIREMENT}" if diversity else ""
    return f"""
    Act as an expert chemist in antioxidant design, with formulation and environmental-fate
    expertise. Optimize the following lead compound into a phenolic antioxidant that is safe
    and sustainable by design.

    PARENT SMILES: {smiles}
    TARGETS: {f"Focus specifically on: {instruction}" if instruction else "Optimise for the score context"}
    CONTEXT/SCORE: {_describe_objective(config)}
    {_substructure_advice(config)}

    REQUIREMENTS:
    - Propose {n} diverse analogs.{diversity_block}
    - Aim for high radical-scavenging activity and a short, plausible synthesis, with low
      toxicity and ready biodegradability designed in rather than traded off.
    - Each analog must be a real, isolable compound that could be stored and formulated: no
      strained, labile or self-reactive motifs, no phenol so activated it autoxidises before use.
    - Avoid toxicophores and persistent or bioaccumulative motifs, and consider what each analog
      degrades into. These are examples, not an exhaustive list.

    RETURN JSON format: {{"analogs": [{", ".join(f'"SMILES{i + 1}"' for i in range(n))}]}}
    """


def _parent_line(label: str, smiles: str, score: Optional[float]) -> str:
    "One parent, with its fitness when we have it."
    if score is None:
        return f"{label}: {smiles}"
    return f"{label}: {smiles}  (score {score:.3f} of 1.000)"


def crossover_prompt(
    smiles1: str,
    smiles2: str,
    instruction: str,
    n: int,
    config: Dict[str, Any],
    score1: Optional[float] = None,
    score2: Optional[float] = None,
    diversity: bool = False,
) -> str:
    diversity_block = f"\n    {_DIVERSITY_REQUIREMENT}" if diversity else ""
    objective = (
        f"Focus on: {instruction}"
        if instruction
        else "Optimize for the project scoring criteria"
    )

    fitness_note = (
        "\n    The scores above are the parents' current values under the scoring "
        "criteria below, on a\n    0-1 scale where higher is better. Favour the "
        "features of the stronger parent, and aim to\n    beat both.\n"
        if (score1 is not None or score2 is not None)
        else ""
    )
    return f"""
    As an expert chemist in antioxidant design, with formulation and environmental-fate
    expertise, perform a molecular crossover between two parents.

    {_parent_line("PARENT 1", smiles1, score1)}
    {_parent_line("PARENT 2", smiles2, score2)}
{fitness_note}

    OBJECTIVE: Create {n} unique hybrid molecules (offspring) that merge the useful features of
    both parents into phenolic antioxidants that are safe and sustainable by design. {objective}.

    Context/Score: {_describe_objective(config)}

    CRITICAL REQUIREMENTS:{diversity_block}
    - Molecules must be chemically realistic, synthetically accessible, and stable enough to
      store and formulate. Ensure all valency rules are followed.
    - Aim for high radical-scavenging activity with low toxicity and ready biodegradability.
    - Avoid toxicophores and persistent or bioaccumulative motifs, and consider what each hybrid
      degrades into. These are examples, not an exhaustive list.
    {_substructure_advice(config)}

    JSON format: {{"hybrids": [{", ".join(f'"SMILES{i + 1}"' for i in range(n))}]}}
    """


def _valid(proposals: Sequence[Any]) -> List[str]:
    out: List[str] = []
    for item in proposals:
        if not isinstance(item, str):
            continue
        try:
            mol = Chem.MolFromSmiles(item)
        except Exception:
            continue
        if mol is None:
            continue
        canonical = Chem.MolToSmiles(mol)
        if canonical not in out:
            out.append(canonical)
    return out


def _first_list(payload: Dict[str, Any], *keys: str) -> List[Any]:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, list):
            return value
    for value in payload.values():
        if isinstance(value, list):
            return value
    return []


class ChatOperator:
    "Chemical editor. Shared by E3's inner loop and the agent's `request_llm_edit`."

    def __init__(
        self,
        model: str = MODEL,
        temperature: float = 0.7,
        api_key: Optional[str] = None,
        client=None,
        max_retries: int = 2,
        base_url: Optional[str] = None,
        diversity_prompt: bool = False,
    ):

        self.diversity_prompt = bool(diversity_prompt)
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self.base_url = base_url
        self.calls = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.failures = 0

        if client is not None:
            self.client = client
            return

        if not base_url:
            raise RuntimeError(
                "the LLM operator needs an OpenAI-compatible endpoint: set WORKER_BASE_URL, "
                "pass base_url, or inject a client"
            )

        import openai

        key = api_key or os.environ.get("WORKER_API_KEY") or "not-required"
        self.client = openai.OpenAI(base_url=base_url, api_key=key)

    def _complete(
        self, prompt: str, temperature: Optional[float] = None
    ) -> Dict[str, Any]:
        for _ in range(self.max_retries + 1):
            try:
                completion = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a helpful assistant that strictly outputs JSON.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=(
                        self.temperature if temperature is None else temperature
                    ),
                    response_format={"type": "json_object"},
                )
                self.calls += 1
                usage = getattr(completion, "usage", None)
                self.tokens_in += getattr(usage, "prompt_tokens", 0) or 0
                self.tokens_out += getattr(usage, "completion_tokens", 0) or 0
                content = completion.choices[0].message.content or "{}"
                try:
                    return json.loads(content)
                except json.JSONDecodeError:
                    match = re.search(r"\{.*\}", content, re.DOTALL)
                    return json.loads(match.group(0)) if match else {}
            except Exception:
                continue

        self.failures += 1
        return {}

    def mutate(
        self,
        smiles: str,
        instruction: str = "",
        n: int = 5,
        config: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        payload = self._complete(
            mutation_prompt(
                smiles, instruction, n, config or {}, diversity=self.diversity_prompt
            )
        )
        return _valid(_first_list(payload, "analogs", "molecules", "smiles"))[:n]

    def crossover(
        self,
        smiles1: str,
        smiles2: str,
        instruction: str = "",
        n: int = 5,
        config: Optional[Dict[str, Any]] = None,
        score1: Optional[float] = None,
        score2: Optional[float] = None,
    ) -> List[str]:
        payload = self._complete(
            crossover_prompt(
                smiles1,
                smiles2,
                instruction,
                n,
                config or {},
                score1,
                score2,
                diversity=self.diversity_prompt,
            ),
            temperature=0.6,
        )
        return _valid(
            _first_list(payload, "hybrids", "offspring", "molecules", "smiles")
        )[:n]

    def render(self, prompt: str) -> Optional[str]:
        "Plain-text rendering, for the expert oracle's prose layer."
        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=200,
            )
            self.calls += 1
            return (completion.choices[0].message.content or "").strip()
        except Exception:
            return None

    def stats(self) -> Dict[str, Any]:
        return {
            "llm_calls": self.calls,
            "llm_tokens_in": self.tokens_in,
            "llm_tokens_out": self.tokens_out,
            "llm_failures": self.failures,
            "llm_model": self.model,
            "llm_base_url": self.base_url,
        }


def make_operator(
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    diversity_prompt: bool = False,
    **kwargs,
):
    "Build the operator. Shares the *worker's* endpoint, never the supervisor's gateway."
    from agentic_ga.agent.worker import SELF_HOSTED_MODEL, resolve_worker_endpoint

    url, key = resolve_worker_endpoint(base_url, api_key)

    model = model or os.environ.get("WORKER_MODEL") or SELF_HOSTED_MODEL
    return ChatOperator(
        model=model,
        base_url=url,
        api_key=key,
        diversity_prompt=diversity_prompt,
        **kwargs,
    )


def make_llm_offspring_gen(
    operator,
    config: Dict[str, Any],
    batch_size: int = 5,
    mutation_rate: float = MOLLEO_MUTATION_RATE,
    graph_ga_fallback: bool = True,
    score_of: Optional[Callable[[str], Optional[float]]] = None,
) -> Callable[..., Set[str]]:
    "An `offspring_gen_func` that generates offspring with the LLM. E3."
    from mol_ga.graph_ga.gen_candidates import mutate as graph_ga_mutate, reproduce

    stats = {
        "llm_offspring": 0,
        "llm_slots_filled": 0,
        "graph_ga_offspring": 0,
        "batches": 0,
        "empty_batches": 0,
        "generations": 0,
        "batch_size": batch_size,
        "graph_ga_mutations": 0,
        "lost_to_mutation": 0,
        "mutation_rate": mutation_rate,
        "graph_ga_fallback": graph_ga_fallback,
    }

    def generate(
        samples: Sequence[str], n_candidates: int, rng, parallel=None
    ) -> Set[str]:
        offspring: Set[str] = set()
        pool = list(samples)
        if not pool:
            return offspring

        stats["generations"] += 1
        n_batches = max(1, -(-n_candidates // max(1, batch_size)))

        slots_filled = 0
        for _ in range(n_batches):
            stats["batches"] += 1

            a = rng.choice(pool)
            b = rng.choice(pool)

            produced = operator.crossover(
                a,
                b,
                "",
                batch_size,
                config,
                score1=score_of(a) if score_of else None,
                score2=score_of(b) if score_of else None,
            )
            if not produced:
                stats["empty_batches"] += 1
                continue
            slots_filled += len(produced)
            for child in produced:

                if rng.random() < mutation_rate:
                    stats["graph_ga_mutations"] += 1
                    mutated = graph_ga_mutate(child, rng)
                    if mutated is None:
                        stats["lost_to_mutation"] += 1
                        continue
                    child = mutated
                offspring.add(child)
        stats["llm_offspring"] += len(offspring)
        stats["llm_slots_filled"] += slots_filled

        if graph_ga_fallback:
            for _ in range(max(0, n_candidates - slots_filled)):
                child = reproduce(
                    rng.choice(pool), rng.choice(pool), mutation_rate, rng
                )
                if child is not None and child not in offspring:
                    stats["graph_ga_offspring"] += 1
                    offspring.add(child)

        offspring.discard(None)
        return offspring

    generate.stats = stats
    return generate
