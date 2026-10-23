"Score-elitist and diversity-aware survivor selection."

import math
from typing import Callable, List, Sequence, Tuple

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

Scored = Tuple[float, str]

_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_FP_CACHE: dict = {}


def fingerprint(smiles: str):
    "Morgan fingerprint, memoised. The GA re-selects the same molecules many times."
    fp = _FP_CACHE.get(smiles)
    if fp is None:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        fp = _MORGAN.GetFingerprint(mol)
        if len(_FP_CACHE) < 200_000:
            _FP_CACHE[smiles] = fp
    return fp


def _ordered(population: Sequence[Scored]) -> List[Scored]:
    "Best first, ties broken by SMILES."
    seen = set()
    unique: List[Scored] = []
    for score, smiles in sorted(population, key=lambda t: (-t[0], t[1])):
        if smiles in seen:
            continue
        seen.add(smiles)
        unique.append((score, smiles))
    return unique


def elitist_selection(
    population_size: int, population: Sequence[Scored]
) -> List[Scored]:
    "`heapq.nlargest` with a deterministic tie-break. E0's score-elitist truncation."
    return _ordered(population)[:population_size]


def diverse_selection(
    population_size: int,
    population: Sequence[Scored],
    frac_elite: float = 0.5,
    min_quality_ratio: float = 0.5,
) -> List[Scored]:
    "Elite fraction by score, the rest by greedy MaxMin Tanimoto distance."
    candidates = _ordered(population)
    if len(candidates) <= population_size:
        return candidates

    n_elite = max(1, min(population_size, int(math.ceil(frac_elite * population_size))))
    selected = candidates[:n_elite]
    n_remaining = population_size - n_elite
    if n_remaining <= 0:
        return selected

    pool = candidates[n_elite:]
    best = candidates[0][0]
    if best > 0:
        floor = min_quality_ratio * best
        gated = [c for c in pool if c[0] >= floor]

        pool = gated if len(gated) >= n_remaining else pool

    fps = {smiles: fingerprint(smiles) for _, smiles in candidates}

    picks: List[Scored] = []
    min_dist = {}
    for score, smiles in pool:
        fp = fps.get(smiles)
        if fp is None:
            min_dist[smiles] = -1.0
            continue
        best = 1.0
        for _, chosen in selected:
            ref = fps.get(chosen)
            if ref is None:
                continue
            d = 1.0 - DataStructs.TanimotoSimilarity(fp, ref)
            if d < best:
                best = d
        min_dist[smiles] = best

    remaining = list(pool)
    while remaining and len(picks) < n_remaining:

        remaining.sort(key=lambda t: (-min_dist[t[1]], t[1]))
        chosen = remaining.pop(0)
        picks.append(chosen)

        chosen_fp = fps.get(chosen[1])
        if chosen_fp is None:
            continue
        for score, smiles in remaining:
            fp = fps.get(smiles)
            if fp is None:
                continue
            d = 1.0 - DataStructs.TanimotoSimilarity(fp, chosen_fp)
            if d < min_dist[smiles]:
                min_dist[smiles] = d

    return _ordered(selected + picks)


def make_diverse_selection(
    frac_elite: float = 0.5, min_quality_ratio: float = 0.5
) -> Callable[[int, Sequence[Scored]], List[Scored]]:
    "Bind the diversity parameters into a `selection_func`."

    def select(population_size: int, population: Sequence[Scored]) -> List[Scored]:
        return diverse_selection(
            population_size,
            population,
            frac_elite=frac_elite,
            min_quality_ratio=min_quality_ratio,
        )

    select.__name__ = (
        f"diverse_selection(frac_elite={frac_elite}, "
        f"min_quality_ratio={min_quality_ratio})"
    )
    return select
