"Molecular fingerprints, clustering, and diversity statistics."

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina

RDLogger.DisableLog("rdApp.*")


FP_RADIUS = 2
FP_BITS = 2048
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)


MIN_MOLECULES_FOR_EVENNESS = 10

_SCAFFOLD_CACHE: Dict[str, str] = {}
_FP_CACHE: Dict[str, Any] = {}
_CACHE_LIMIT = 200_000


def fingerprint(smiles: str) -> Optional[Any]:
    "Morgan fingerprint, memoised. `None` if RDKit cannot parse the SMILES."
    if smiles in _FP_CACHE:
        return _FP_CACHE[smiles]
    mol = Chem.MolFromSmiles(smiles)
    fp = _MORGAN.GetFingerprint(mol) if mol is not None else None
    if len(_FP_CACHE) < _CACHE_LIMIT:
        _FP_CACHE[smiles] = fp
    return fp


def fingerprints(smiles: Sequence[str]) -> List[Optional[Any]]:
    "Positional: index `i` is `None` iff `smiles[i]` did not parse."
    return [fingerprint(s) for s in smiles]


def murcko(smiles: str) -> str:
    "Murcko scaffold SMILES; '' for acyclic molecules, '?' if RDKit fails."
    cached = _SCAFFOLD_CACHE.get(smiles)
    if cached is not None:
        return cached
    try:
        mol = Chem.MolFromSmiles(smiles)
        scaffold = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol))
    except Exception:
        scaffold = "?"
    if len(_SCAFFOLD_CACHE) < _CACHE_LIMIT:
        _SCAFFOLD_CACHE[smiles] = scaffold
    return scaffold


def shannon_entropy(counts: Sequence[int]) -> float:
    "Base-2 Shannon entropy of a count vector, in bits."
    total = sum(counts)
    if total <= 0:
        return 0.0

    return -sum((c / total) * math.log2(c / total) for c in counts if c > 0) + 0.0


def condensed_distances(fps: Sequence[Optional[Any]]) -> Tuple[List[float], int]:
    "Lower-triangle Tanimoto distances over the parseable fingerprints, flattened."
    valid = [f for f in fps if f is not None]
    n = len(valid)
    distances: List[float] = []
    for i in range(1, n):
        distances.extend(
            1.0 - s for s in DataStructs.BulkTanimotoSimilarity(valid[i], valid[:i])
        )
    return distances, n


def _pair(distances: Sequence[float], i: int, j: int) -> float:
    "Distance between valid molecules i and j, from the condensed form."
    if i == j:
        return 0.0
    if i < j:
        i, j = j, i
    return distances[i * (i - 1) // 2 + j]


def mean_nn_distance(distances: Sequence[float], n: int) -> float:
    "Mean over molecules of (1 - max similarity to any other molecule)."
    if n < 2:
        return float("nan")
    total = 0.0
    for i in range(n):
        total += min(_pair(distances, i, j) for j in range(n) if j != i)
    return total / n


def mean_pairwise_distance(distances: Sequence[float]) -> float:
    "Return mean Tanimoto distance over all unordered pairs."
    return (sum(distances) / len(distances)) if distances else float("nan")


@dataclass(frozen=True)
class ClusterStats:
    "Butina cluster statistics for one population."

    cutoff: float
    n_molecules: int
    n_clusters: int
    entropy: float
    evenness: float
    largest_share: float

    @property
    def effective_chemotypes(self) -> float:
        "Return the effective number of equally populated clusters, 2**H."
        return 2.0**self.entropy


def cluster_sizes(distances: Sequence[float], n: int, cutoff: float) -> List[int]:
    "Butina cluster sizes, descending. This is the count vector for the entropy."
    if n <= 0:
        return []
    if n == 1:
        return [1]
    clusters = Butina.ClusterData(list(distances), n, cutoff, isDistData=True)
    return sorted((len(c) for c in clusters), reverse=True)


def cluster_stats(distances: Sequence[float], n: int, cutoff: float) -> ClusterStats:
    sizes = cluster_sizes(distances, n, cutoff)
    if not sizes:
        return ClusterStats(cutoff, 0, 0, 0.0, 0.0, 0.0)
    entropy = shannon_entropy(sizes)

    evenness = (entropy / math.log2(n)) if n >= MIN_MOLECULES_FOR_EVENNESS else 0.0
    return ClusterStats(
        cutoff=cutoff,
        n_molecules=n,
        n_clusters=len(sizes),
        entropy=entropy,
        evenness=evenness,
        largest_share=sizes[0] / n,
    )


def cluster_count(smiles: Sequence[str], cutoff: float) -> int:
    "Number of Butina clusters over a list of SMILES. The convenience form, for the independent evaluation."
    distances, n = condensed_distances(fingerprints(smiles))
    return len(cluster_sizes(distances, n, cutoff))
