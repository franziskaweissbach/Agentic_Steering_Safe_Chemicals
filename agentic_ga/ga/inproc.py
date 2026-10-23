"In-process implementation of the genetic-algorithm population port."

import math
import random
from typing import Any, Dict, List, Optional, Sequence


from mol_ga.cached_function import CachedBatchFunction
from mol_ga.general_ga import run_ga_maximization
from mol_ga.graph_ga.gen_candidates import graph_ga_blended_generation
from mol_ga.sample_population import uniform_quantile_sampling
from rdkit import Chem

from agentic_ga.oracle.properties import (
    DEFAULT_SCALE_SPEC,
    HARD_FAIL_SCORE,
    calculate_scaled_score,
    scaled_breakdown,
)
from agentic_ga.oracle.alerts import check_structural_alerts

from agentic_ga.agent.budget import OracleBuffer, canonical
from agentic_ga.ga.port import (
    ACTION_ADD,
    ACTION_ADVANCE,
    ACTION_CONFIG,
    ACTION_CROSSOVER,
    ACTION_DELETE,
    ACTION_MUTATE,
    AdvanceResult,
    ConfigPatch,
    Molecule,
    ORIGIN_GA,
    ORIGIN_LLM_CROSSOVER,
    ORIGIN_LLM_MUTATION,
    ORIGIN_MANUAL,
    ORIGIN_START,
)
from agentic_ga.ga.selection import elitist_selection

ORACLE_KEYS = {
    "Prob RB": "Prob_RB",
    "SAScore": "SAScore",
    "BDE": "BDE",
    "IP": "IP",
    "LogKow": "LogKow",
}


REFERENCE_COMPONENTS = tuple(
    {"prop": prop, "goal": "maximize", "weight": 1.0} for prop in ORACLE_KEYS
)
REFERENCE_SPEC = {prop: dict(shape) for prop, shape in DEFAULT_SCALE_SPEC.items()}


def default_components(
    weights: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    "Return the Phase A objective with equal component weights."
    weights = weights or {}
    return [
        {"prop": prop, "goal": "maximize", "weight": float(weights.get(prop, 1.0))}
        for prop in ORACLE_KEYS
    ]


def default_config(
    alerts: Optional[List[Dict[str, str]]] = None,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    return {
        "score_mode": "scaled",
        "require_phenol": True,
        "manual_scoring_components": default_components(weights),
        "scale_spec": {k: dict(v) for k, v in DEFAULT_SCALE_SPEC.items()},
        "wanted_substructures": [],
        "unwanted_substructures": [],
        "alerts": list(alerts or []),
    }


class InProcessGA:
    "Headless `PopulationPort` for the experiment grid."

    def __init__(
        self,
        starting_smiles: Sequence[str],
        seed: int,
        config: Optional[Dict[str, Any]] = None,
        population_size: int = 120,
        offspring_size: int = 70,
        max_unique_evals: int = 10_000,
        freq_log: int = 100,
        patience: Optional[int] = 5,
        property_provider=None,
        selection_func=None,
        offspring_gen_func=None,
        llm_mutate=None,
        llm_crossover=None,
        trace=None,
        reject_patterns=None,
    ):
        self.config = config or default_config()
        self.population_size = population_size
        self.offspring_size = offspring_size
        self.selection_func = selection_func or elitist_selection

        self._reject_patterns = list(reject_patterns or ())

        self.offspring_gen_func = offspring_gen_func or graph_ga_blended_generation
        if self._reject_patterns:
            self.offspring_gen_func = self._with_oversampling(self.offspring_gen_func)
        self.trace = trace
        self._llm_mutate = llm_mutate
        self._llm_crossover = llm_crossover

        if property_provider is None:
            from agentic_ga.oracle.cache import PropertyCache

            property_provider = PropertyCache().provider
        self._provider = property_provider

        self._rng = random.Random(seed)
        self.seed = seed
        self.generation = 0
        self.round = 0
        self._llm_calls = 0

        self.buffer = OracleBuffer(
            self._score_batch,
            max_unique_evals=max_unique_evals,
            freq_log=freq_log,
            patience=patience,
            floor_score=HARD_FAIL_SCORE,
            reject_patterns=self._reject_patterns,
        )
        self._cached = CachedBatchFunction(self.buffer)

        self._detail: Dict[str, Dict[str, Any]] = {}
        self._origin: Dict[str, str] = {}

        start = sorted({canonical(s) for s in starting_smiles} - {None})
        if not start:
            raise ValueError("starting population contains no valid SMILES")
        for smiles in start:
            self._origin[smiles] = ORIGIN_START
        scores = self._cached.eval_batch(start)
        self.population = self.selection_func(
            self.population_size, list(zip(scores, start))
        )

    def _survives(self, smiles: str) -> bool:

        return not self.buffer.reject(smiles)

    def _with_oversampling(self, gen_func, max_attempts: int = 4):
        "Wrap an offspring generator so a filtered arm still fills its offspring batch."

        def wrapped(samples, n_to_generate, rng, *args, **kwargs):
            survivors, seen = [], set()
            observed_rejects = observed_total = 0
            for _ in range(max_attempts):
                shortfall = n_to_generate - len(survivors)
                if shortfall <= 0:
                    break
                rate = observed_rejects / observed_total if observed_total else 0.2
                ask = min(
                    int(math.ceil(shortfall / max(1.0 - rate, 0.05))),
                    10 * n_to_generate,
                )
                batch = gen_func(samples, ask, rng, *args, **kwargs)
                observed_total += len(batch)
                for smiles in batch:
                    if smiles in seen:
                        continue
                    seen.add(smiles)
                    if self._survives(smiles):
                        survivors.append(smiles)
                    else:
                        observed_rejects += 1
            return set(survivors[:n_to_generate])

        return wrapped

    def _live_score(self, smiles: str, values: Dict[str, float]) -> float:
        "Score under the objective currently in force. This is what the GA climbs."
        return calculate_scaled_score(
            smiles,
            self.config.get("manual_scoring_components", []),
            values,
            require_phenol=self.config.get("require_phenol", True),
            wanted_substructures=self.config.get("wanted_substructures", []),
            unwanted_substructures=self.config.get("unwanted_substructures", []),
            spec=self.config.get("scale_spec") or DEFAULT_SCALE_SPEC,
        )

    def _reference_score(self, smiles: str, values: Dict[str, float]) -> float:
        "Score under the frozen equal-weight objective. Identical in every arm."
        return calculate_scaled_score(
            smiles,
            REFERENCE_COMPONENTS,
            values,
            require_phenol=True,
            spec=REFERENCE_SPEC,
        )

    def _score_batch(self, smiles_list: Sequence[str]) -> List[float]:
        "Score fresh molecules and stash their property detail."
        predictions = self._provider(list(smiles_list))
        by_smiles = {p.get("smiles"): p for p in predictions if isinstance(p, dict)}
        alerts_spec = self.config.get("alerts", [])
        spec = self.config.get("scale_spec") or DEFAULT_SCALE_SPEC
        components = self.config.get("manual_scoring_components", [])

        scores, reference = [], {}
        for smiles in smiles_list:
            prediction = by_smiles.get(smiles) or {}
            values = {prop: prediction.get(key) for prop, key in ORACLE_KEYS.items()}

            mol = Chem.MolFromSmiles(smiles)
            if mol is None or any(v is None for v in values.values()):

                self._detail[smiles] = {
                    "properties": {},
                    "breakdown": {},
                    "alerts": [],
                    "error": "no prediction",
                }
                scores.append(HARD_FAIL_SCORE)
                reference[smiles] = HARD_FAIL_SCORE
                continue

            values = {k: float(v) for k, v in values.items()}
            try:
                breakdown = scaled_breakdown(components, values, spec)
            except Exception:
                breakdown = {}
            found = check_structural_alerts(mol, alerts_spec) or {}
            self._detail[smiles] = {
                "properties": values,
                "breakdown": breakdown,
                "alerts": sorted(found),
            }

            scores.append(self._live_score(smiles, values))
            reference[smiles] = self._reference_score(smiles, values)

        self.buffer.set_reference(reference)
        return scores

    def _rescore_all(self) -> None:
        "Recompute live scores after a scoring-config change."
        revised = {}
        for smiles, detail in self._detail.items():
            values = detail.get("properties")
            if not values:
                continue
            revised[smiles] = self._live_score(smiles, values)
            try:
                detail["breakdown"] = scaled_breakdown(
                    self.config.get("manual_scoring_components", []),
                    values,
                    self.config.get("scale_spec") or DEFAULT_SCALE_SPEC,
                )
            except Exception:
                detail["breakdown"] = {}

        self.buffer.set_live(revised)

        self._cached.cache = {}

        smiles = [s for _, s in self.population]
        self.population = self.selection_func(
            self.population_size, list(zip(self._cached.eval_batch(smiles), smiles))
        )

    def _molecule(self, smiles: str, score: float) -> Molecule:
        detail = self._detail.get(smiles, {})
        return Molecule(
            smiles=smiles,
            score=score,
            properties=detail.get("properties", {}),
            breakdown=detail.get("breakdown", {}),
            alerts=tuple(detail.get("alerts", ())),
            origin=self._origin.get(smiles, ORIGIN_GA),
            generation=self.generation,
        )

    def get_population(self) -> List[Molecule]:
        return [self._molecule(s, sc) for sc, s in self.population]

    def get_scoring_config(self) -> Dict[str, Any]:
        return {k: v for k, v in self.config.items() if k != "alerts"} | {
            "n_alerts": len(self.config.get("alerts", []))
        }

    def set_round(self, index: int) -> None:
        self.round = index

    def get_state(self) -> Dict[str, Any]:
        return {
            "round": self.round,
            "generation": self.generation,
            "unique_evals": self.buffer.unique_evals,
            "max_unique_evals": self.buffer.max_unique_evals,
            "budget_remaining": self.buffer.remaining,
            "population_size": len(self.population),
            "llm_calls": self._llm_calls,
            "exhausted": self.buffer.exhausted,
            "out_of_patience": self.buffer.out_of_patience,
            "out_of_novelty": self.buffer.out_of_novelty,
        }

    def advance_ga(
        self, n_generations: int = 1, seed: Optional[int] = None
    ) -> AdvanceResult:
        if seed is not None:

            self._rng = random.Random(seed)

        before_evals = self.buffer.unique_evals
        before_smiles = {s for _, s in self.population}
        gen_info: List[Dict[str, Any]] = []
        stopped = None
        ran = 0

        for _ in range(n_generations):
            if self.buffer.exhausted or self.buffer.remaining == 0:
                stopped = "budget_exhausted"
                break

            results = run_ga_maximization(
                scoring_func=self._cached,
                starting_population_smiles=sorted(s for _, s in self.population),
                sampling_func=uniform_quantile_sampling,
                offspring_gen_func=self.offspring_gen_func,
                selection_func=self.selection_func,
                max_generations=1,
                population_size=self.population_size,
                offspring_size=self.offspring_size,
                rng=self._rng,
            )
            self.population = list(results.population)
            gen_info.extend(results.gen_info)
            self.generation += 1
            ran += 1

            for _, smiles in self.population:
                self._origin.setdefault(smiles, ORIGIN_GA)

            self.buffer.note_generation()

            if self.buffer.exhausted:
                stopped = "budget_exhausted"
                break
            if self.buffer.out_of_patience:
                stopped = "patience"
                break
            if self.buffer.out_of_novelty:
                stopped = "no_novelty"
                break

        best = max((s for s, _ in self.population), default=None)
        new = len({s for _, s in self.population} - before_smiles)
        result = AdvanceResult(
            generations_run=ran,
            generation=self.generation,
            unique_evals=self.buffer.unique_evals - before_evals,
            new_molecules=new,
            best_score=best,
            gen_info=gen_info,
            stopped_reason=stopped,
        )
        self.log_action(
            ACTION_ADVANCE,
            {
                "generations": ran,
                "evals": result.unique_evals,
                "best": best,
                "stopped": stopped,
            },
        )
        return result

    def delete_molecules(self, smiles: Sequence[str], reason: str = "") -> int:
        targets = {canonical(s) or s for s in smiles}
        keep = [(sc, s) for sc, s in self.population if s not in targets]
        removed = len(self.population) - len(keep)

        if keep:
            self.population = keep
        else:
            removed = 0
        self.log_action(
            ACTION_DELETE,
            {"requested": len(targets), "removed": removed, "reason": reason},
        )
        return removed

    def add_molecules(
        self, smiles: Sequence[str], origin: str = ORIGIN_MANUAL
    ) -> List[Molecule]:
        existing = {s for _, s in self.population}
        fresh = []
        for s in smiles:
            key = canonical(s)
            if key is None or key in existing or key in fresh:
                continue
            fresh.append(key)
        if not fresh:
            return []

        for key in fresh:
            self._origin.setdefault(key, origin)
        scores = self._cached.eval_batch(fresh)
        added = [self._molecule(s, sc) for s, sc in zip(fresh, scores)]

        merged = self.population + list(zip(scores, fresh))
        self.population = self.selection_func(self.population_size, merged)
        self.log_action(
            ACTION_ADD,
            {"requested": len(smiles), "added": len(added), "origin": origin},
        )
        return added

    def _llm_children(self, proposals: Sequence[str], origin: str) -> List[Molecule]:
        "Score LLM proposals *without* inserting them."
        keys = []
        for s in proposals:
            key = canonical(s)
            if key is not None and key not in keys:
                keys.append(key)
        if not keys:
            return []
        for key in keys:
            self._origin.setdefault(key, origin)
        scores = self._cached.eval_batch(keys)
        pairs = sorted(zip(scores, keys), key=lambda t: (-t[0], t[1]))
        return [self._molecule(s, sc) for sc, s in pairs]

    def mutate_llm(
        self, smiles: str, instruction: str = "", n: int = 5
    ) -> List[Molecule]:
        if self._llm_mutate is None:
            return []
        self._llm_calls += 1
        proposals = self._llm_mutate(smiles, instruction, n, self.config) or []
        children = self._llm_children(proposals, ORIGIN_LLM_MUTATION)
        self.log_action(
            ACTION_MUTATE,
            {
                "parent": smiles,
                "instruction": instruction,
                "proposed": len(proposals),
                "valid": len(children),
            },
        )
        return children[:n]

    def crossover_llm(
        self, smiles1: str, smiles2: str, instruction: str = "", n: int = 5
    ) -> List[Molecule]:
        if self._llm_crossover is None:
            return []
        self._llm_calls += 1

        proposals = (
            self._llm_crossover(
                smiles1,
                smiles2,
                instruction,
                n,
                self.config,
                self.buffer.live_score(smiles1),
                self.buffer.live_score(smiles2),
            )
            or []
        )
        children = self._llm_children(proposals, ORIGIN_LLM_CROSSOVER)
        self.log_action(
            ACTION_CROSSOVER,
            {
                "parents": [smiles1, smiles2],
                "instruction": instruction,
                "proposed": len(proposals),
                "valid": len(children),
            },
        )
        return children[:n]

    def update_scoring_config(self, patch: ConfigPatch) -> Dict[str, Any]:
        if patch.is_empty():
            return self.get_scoring_config()

        if patch.weights:
            for component in self.config["manual_scoring_components"]:
                if component["prop"] in patch.weights:
                    component["weight"] = float(patch.weights[component["prop"]])
        if patch.scale_spec:
            spec = self.config.setdefault(
                "scale_spec", {k: dict(v) for k, v in DEFAULT_SCALE_SPEC.items()}
            )
            for prop, shape in patch.scale_spec.items():
                if prop in spec:
                    spec[prop] = {**spec[prop], **shape}
        if patch.wanted_substructures:
            self.config["wanted_substructures"] = list(patch.wanted_substructures)
        if patch.unwanted_substructures:
            self.config["unwanted_substructures"] = list(patch.unwanted_substructures)

        self._rescore_all()
        self.log_action(
            ACTION_CONFIG,
            {
                "weights": patch.weights,
                "scale_spec": patch.scale_spec,
                "wanted": patch.wanted_substructures,
                "unwanted": patch.unwanted_substructures,
            },
        )
        return self.get_scoring_config()

    def log_action(
        self, action_type: str, payload: Optional[Dict[str, Any]] = None
    ) -> None:
        if self.trace is not None:
            self.trace.event("action", action_type=action_type, payload=payload or {})
