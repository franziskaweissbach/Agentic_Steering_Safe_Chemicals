"Frozen post-campaign suitability and diversity evaluation."

import json
import pathlib
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors


from agentic_ga import paths
from agentic_ga.agent.similarity import cluster_count
from agentic_ga.agent.similarity import fingerprints as shared_fingerprints

RDLogger.DisableLog("rdApp.*")


CLUSTER_CUTOFF = 0.35
CLUSTER_SENSITIVITY_CUTOFFS = (0.3, 0.4)


MW_BAND = (90.0, 500.0)

TOP_K = 100


def _load_frozen_spec() -> Dict[str, Dict[str, Any]]:
    "The default objective's scale spec, copied so a config mutation elsewhere cannot reach it."
    from agentic_ga.oracle.properties import DEFAULT_SCALE_SPEC

    return {prop: dict(shape) for prop, shape in DEFAULT_SCALE_SPEC.items()}


FROZEN_SPEC = _load_frozen_spec()


BANDS: Dict[str, Tuple[Optional[float], Optional[float]]] = {
    "Prob RB": (0.75, None),
    "LogKow": (None, 3.0),
    "IP": (150.0, 180.0),
    "BDE": (76.0, 86.0),
    "Molecular Weight": MW_BAND,
}

ALERTS_PATH = paths.DATA / "structural_alerts.json"


ALERT_ENDPOINTS: Tuple[str, ...] = (
    "aquatic_toxicity",
    "genotoxicity",
    "glaxo_reactive",
    "un_bretherick",
)


def load_alerts(
    endpoints: Sequence[str] = ALERT_ENDPOINTS, path: Optional[pathlib.Path] = None
) -> List[Dict[str, Any]]:
    frozen = json.loads((path or ALERTS_PATH).read_text())
    return [a for a in frozen["alerts"] if a["endpoint"] in endpoints]


def alerts_hash(path: Optional[pathlib.Path] = None) -> str:
    return json.loads((path or ALERTS_PATH).read_text()).get("hash", "")


def evaluation_spec() -> Dict[str, Any]:
    "Everything that defines the evaluation, for hashing into every scored record."
    return {
        "bands": {k: list(v) for k, v in sorted(BANDS.items())},
        "scale_spec": FROZEN_SPEC,
        "top_k": TOP_K,
        "alerts_hash": alerts_hash(),
        "alert_endpoints": list(ALERT_ENDPOINTS),
        "requires_synthesis": True,
        "cluster_cutoff": CLUSTER_CUTOFF,
        "cluster_sensitivity_cutoffs": list(CLUSTER_SENSITIVITY_CUTOFFS),
    }


@dataclass
class MoleculeVerdict:
    smiles: str
    passes: Dict[str, bool]
    n_alerts: int
    alerts: List[str] = field(default_factory=list)

    solved: Optional[bool] = None

    require_solved: bool = False

    @property
    def bands_pass(self) -> bool:
        return all(self.passes.values())

    @property
    def synthesis_known(self) -> bool:
        return self.solved is not None

    @property
    def suitable(self) -> bool:
        "Require property bands, no alerts, and optionally a retrosynthetic route."
        core = self.bands_pass and self.n_alerts == 0
        if not self.require_solved:
            return core
        return core and self.solved is True


class IndependentEvaluation:
    def __init__(
        self,
        alert_endpoints: Sequence[str] = ALERT_ENDPOINTS,
        alerts_path: Optional[pathlib.Path] = None,
        solved: Optional[Dict[str, bool]] = None,
        require_solved: bool = True,
    ):
        "`solved` maps canonical SMILES to AiZynthFinder solvability."
        self.solved = dict(solved or {})

        self.require_solved = bool(require_solved and solved is not None)
        self.alert_endpoints = tuple(alert_endpoints)
        entries = load_alerts(alert_endpoints, alerts_path)
        self._alerts = [(a["name"], Chem.MolFromSmarts(a["pattern"])) for a in entries]
        missing = [name for name, pattern in self._alerts if pattern is None]
        if missing:
            raise ValueError(f"frozen alert set has unparseable SMARTS: {missing}")

    def verdict(self, smiles: str, properties: Dict[str, float]) -> MoleculeVerdict:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return MoleculeVerdict(
                smiles,
                {k: False for k in BANDS},
                0,
                [],
                solved=None,
                require_solved=self.require_solved,
            )

        values = dict(properties)
        values.setdefault("Molecular Weight", Descriptors.MolWt(mol))

        passes = {}
        for prop, (low, high) in BANDS.items():
            value = values.get(prop)
            if value is None:
                passes[prop] = False
                continue
            value = float(value)
            passes[prop] = (low is None or value >= low) and (
                high is None or value <= high
            )

        found = sorted(
            name for name, pattern in self._alerts if mol.HasSubstructMatch(pattern)
        )
        return MoleculeVerdict(
            smiles,
            passes,
            len(found),
            found,
            solved=self.solved.get(smiles),
            require_solved=self.require_solved,
        )

    def score_run(
        self,
        ranked: Sequence[Tuple[str, float]],
        properties: Dict[str, Dict[str, float]],
        top_k: int = TOP_K,
    ) -> Dict[str, Any]:
        "Evaluate one run's top-`top_k` molecules, ranked by reference score."
        top = list(ranked)[:top_k]
        verdicts = [
            self.verdict(smiles, properties.get(smiles, {})) for smiles, _ in top
        ]

        suitable = [v for v in verdicts if v.suitable]
        suitable_smiles = [v.smiles for v in suitable]
        clusters = _butina_clusters(suitable_smiles, CLUSTER_CUTOFF)

        suitable_no_synth = [v for v in verdicts if v.bands_pass and v.n_alerts == 0]
        clusters_no_synth = (
            clusters
            if not self.require_solved
            else _butina_clusters([v.smiles for v in suitable_no_synth], CLUSTER_CUTOFF)
        )

        cluster_sensitivity = {
            f"distinct_suitable_clusters_cut{c:g}".replace(".", ""): _butina_clusters(
                suitable_smiles, c
            )
            for c in CLUSTER_SENSITIVITY_CUTOFFS
        }

        known = [v for v in verdicts if v.synthesis_known]
        coverage = len(known) / len(verdicts) if verdicts else 0.0

        band_pass = {}
        for prop in BANDS:
            hits = sum(1 for v in verdicts if v.passes.get(prop))
            band_pass[prop] = hits / len(verdicts) if verdicts else 0.0

        smiles_list = [v.smiles for v in verdicts]
        return {
            "n_suitable": len(suitable),
            "distinct_suitable_clusters": clusters,
            "n_suitable_no_synth": len(suitable_no_synth),
            "distinct_suitable_clusters_no_synth": clusters_no_synth,
            "cluster_cutoff": CLUSTER_CUTOFF,
            **cluster_sensitivity,
            "n_evaluated": len(verdicts),
            "requires_synthesis": self.require_solved,
            "synthesis_coverage": coverage,
            "n_solved": sum(1 for v in verdicts if v.solved is True),
            "n_unsolved": sum(1 for v in verdicts if v.solved is False),
            "n_synthesis_unknown": len(verdicts) - len(known),
            "solve_rate": (
                (sum(1 for v in known if v.solved) / len(known)) if known else 0.0
            ),
            "mean_alerts": (
                (sum(v.n_alerts for v in verdicts) / len(verdicts)) if verdicts else 0.0
            ),
            "alert_free_fraction": (
                (sum(1 for v in verdicts if v.n_alerts == 0) / len(verdicts))
                if verdicts
                else 0.0
            ),
            "bands_pass_fraction": (
                (sum(1 for v in verdicts if v.bands_pass) / len(verdicts))
                if verdicts
                else 0.0
            ),
            "per_band_pass_fraction": band_pass,
            "mean_score_top_k": (sum(s for _, s in top) / len(top)) if top else 0.0,
            "best_score": top[0][1] if top else 0.0,
            **diversity_metrics(smiles_list),
        }


def _butina_clusters(smiles: Sequence[str], cutoff: float = CLUSTER_CUTOFF) -> int:
    "Number of Butina clusters over ECFP4 at `cutoff` Tanimoto distance."
    return cluster_count(smiles, cutoff)


def _fingerprints(smiles: Iterable[str]) -> List[Any]:
    "Parseable fingerprints only, from the one shared definition in `core.similarity`."
    return [fp for fp in shared_fingerprints(list(smiles)) if fp is not None]


def diversity_metrics(smiles: Sequence[str]) -> Dict[str, Any]:
    "PMO's `diversity_top100`: mean pairwise Tanimoto distance over the set."
    fps = _fingerprints(smiles)

    if len(fps) < 2:
        mean_distance = 0.0
    else:
        total, pairs = 0.0, 0
        for i in range(len(fps) - 1):
            sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
            total += sum(1.0 - s for s in sims)
            pairs += len(sims)
        mean_distance = total / pairs if pairs else 0.0

    return {
        "diversity_top100": mean_distance,
        "int_div1": mean_distance,
        "n_molecules": len(smiles),
    }


def main() -> int:
    "Print the definition and its hash."
    from agentic_ga.agent.trace import content_hash

    spec = evaluation_spec()
    print(f"evaluation hash: {content_hash(spec)}")
    print(f"alerts hash:     {spec['alerts_hash']}")
    print(
        f"alerts:          {len(load_alerts())} patterns over "
        f"{len(ALERT_ENDPOINTS)} endpoints"
    )
    print(
        f"Butina cutoff:   {CLUSTER_CUTOFF} (sensitivity "
        f"{', '.join(str(c) for c in CLUSTER_SENSITIVITY_CUTOFFS)})\n"
    )
    print(f"{'band':20} {'low':>10} {'high':>10}")
    for prop, (low, high) in sorted(BANDS.items()):
        print(
            f"{prop:20} {'-' if low is None else f'{low:10.3f}':>10} "
            f"{'-' if high is None else f'{high:10.3f}':>10}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
