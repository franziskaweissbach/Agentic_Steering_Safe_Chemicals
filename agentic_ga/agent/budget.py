"Oracle-budget accounting, stopping rules, and PMO AUC metrics."

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


PATIENCE_MIN_BUFFER = 100
PATIENCE_THRESHOLD = 1e-3


NOVELTY_PATIENCE = 5
NOVELTY_MIN_NEW = 1


class BudgetExhausted(RuntimeError):
    "The unique-evaluation budget for this campaign is spent."


def canonical(smiles: str) -> Optional[str]:
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        return None
    return Chem.MolToSmiles(mol, canonical=True) if mol is not None else None


def top_auc(
    buffer: Dict[str, Tuple[float, int]],
    top_n: int,
    finish: bool,
    freq_log: int,
    max_oracle_calls: int,
) -> float:
    "PMO's `top_auc`, reproduced."
    if not buffer or max_oracle_calls <= 0:
        return 0.0

    ordered = sorted(buffer.items(), key=lambda kv: kv[1][1])
    total, previous, called = 0.0, 0.0, 0

    for idx in range(freq_log, min(len(ordered), max_oracle_calls), freq_log):
        window = sorted(ordered[:idx], key=lambda kv: kv[1][0], reverse=True)[:top_n]
        top_now = sum(v[0] for _, v in window) / len(window)
        total += freq_log * (top_now + previous) / 2
        previous = top_now
        called = idx

    window = sorted(ordered, key=lambda kv: kv[1][0], reverse=True)[:top_n]
    top_now = sum(v[0] for _, v in window) / len(window)
    total += (len(ordered) - called) * (top_now + previous) / 2

    if finish and len(ordered) < max_oracle_calls:
        total += (max_oracle_calls - len(ordered)) * top_now

    return total / max_oracle_calls


@dataclass
class Checkpoint:
    "The state of the search at one logging interval, on reference scores."

    evals: int
    top1: float
    top10: float
    top100: float


class OracleBuffer:
    "Budget-enforcing, trajectory-recording wrapper around a scoring function."

    def __init__(
        self,
        score_fn: Callable[[Sequence[str]], Sequence[float]],
        max_unique_evals: int = 10_000,
        freq_log: int = 100,
        patience: Optional[int] = 5,
        floor_score: float = -1.0,
        on_exhausted: str = "floor",
        novelty_patience: Optional[int] = NOVELTY_PATIENCE,
        novelty_min_new: int = NOVELTY_MIN_NEW,
        reject_patterns: Optional[Sequence[Any]] = None,
    ):
        if on_exhausted not in ("floor", "raise"):
            raise ValueError("on_exhausted must be 'floor' or 'raise'")
        self._score_fn = score_fn
        self.max_unique_evals = max_unique_evals
        self.freq_log = freq_log
        self.patience = patience
        self.floor_score = floor_score
        self.on_exhausted = on_exhausted
        self.novelty_patience = novelty_patience
        self.novelty_min_new = novelty_min_new

        self.mol_buffer: Dict[str, Tuple[float, int]] = {}
        self.reference: Dict[str, float] = {}
        self.checkpoints: List[Checkpoint] = []
        self.exhausted = False

        self._next_log = freq_log
        self._best_checkpoint = -math.inf

        self._stale_generations = 0
        self._prev_top100 = 0.0
        self._barren_generations = 0
        self._evals_at_last_generation = 0

        self._reject_patterns = list(reject_patterns or ())

        self._rejected: set = set()
        self.n_rejected_calls = 0

    @property
    def unique_evals(self) -> int:
        return len(self.mol_buffer)

    @property
    def remaining(self) -> int:
        return max(0, self.max_unique_evals - self.unique_evals)

    def note_generation(self) -> None:
        "Advance live-objective and novelty patience once per GA generation."

        if self.unique_evals > PATIENCE_MIN_BUFFER:
            top100 = self._mean_top_live(100)
            if (top100 - self._prev_top100) < PATIENCE_THRESHOLD:
                self._stale_generations += 1
            else:
                self._stale_generations = 0
            self._prev_top100 = top100

        produced = self.unique_evals - self._evals_at_last_generation
        self._evals_at_last_generation = self.unique_evals
        if produced < self.novelty_min_new:
            self._barren_generations += 1
        else:
            self._barren_generations = 0

    @property
    def out_of_patience(self) -> bool:
        return self.patience is not None and self._stale_generations >= self.patience

    @property
    def out_of_novelty(self) -> bool:
        "No generation has produced a new molecule for `novelty_patience` generations."
        return (
            self.novelty_patience is not None
            and self._barren_generations >= self.novelty_patience
        )

    def set_reference(self, mapping: Dict[str, float]) -> None:
        "Register frozen-objective scores. Written once per molecule; never revised."
        for smiles, value in mapping.items():
            self.reference.setdefault(smiles, float(value))

    def set_live(self, mapping: Dict[str, float]) -> None:
        "Revise live scores after an objective change, preserving call indices."
        for smiles, value in mapping.items():
            record = self.mol_buffer.get(smiles)
            if record is not None:
                self.mol_buffer[smiles] = (float(value), record[1])

    def metric_buffer(self) -> Dict[str, Tuple[float, int]]:
        "`mol_buffer` with live scores swapped for reference scores. Metrics use this."
        return {
            smiles: (self.reference.get(smiles, live), idx)
            for smiles, (live, idx) in self.mol_buffer.items()
        }

    def _mean_top(self, n: int) -> float:
        "Top-`n` mean on reference scores. Every reported metric goes through here."
        if not self.mol_buffer:
            return 0.0
        scores = [
            self.reference.get(s, live) for s, (live, _) in self.mol_buffer.items()
        ]
        top = sorted(scores, reverse=True)[:n]
        return sum(top) / len(top)

    def _mean_top_live(self, n: int) -> float:
        "Return the top-n mean under the current live objective."
        if not self.mol_buffer:
            return 0.0
        top = sorted((live for live, _ in self.mol_buffer.values()), reverse=True)[:n]
        return sum(top) / len(top)

    def _record_checkpoints(self) -> None:
        "Snapshot every `freq_log` unique evaluations, as PMO logs."
        while self.unique_evals >= self._next_log:
            checkpoint = Checkpoint(
                evals=self._next_log,
                top1=self._mean_top(1),
                top10=self._mean_top(10),
                top100=self._mean_top(100),
            )
            self.checkpoints.append(checkpoint)
            self._best_checkpoint = max(self._best_checkpoint, checkpoint.top100)
            self._next_log += self.freq_log

    def reject(self, smiles: str) -> bool:
        "Does this molecule match a reject pattern? Memoised, and counted."
        if not self._reject_patterns:
            return False
        from rdkit import Chem

        key = canonical(smiles)
        if key is None:

            return False
        if key in self._rejected:
            self.n_rejected_calls += 1
            return True
        mol = Chem.MolFromSmiles(key)
        if mol is not None and any(
            mol.HasSubstructMatch(p) for p in self._reject_patterns
        ):
            self._rejected.add(key)
            self.n_rejected_calls += 1
            return True
        return False

    @property
    def n_rejected_unique(self) -> int:
        "Distinct molecules the filter has refused to score."
        return len(self._rejected)

    def __call__(self, smiles_list: Sequence[str]) -> List[float]:

        canon = [canonical(s) for s in smiles_list]
        unseen: List[str] = []
        for key in canon:
            if key is not None and key not in self.mol_buffer and key not in unseen:
                unseen.append(key)

        if self._reject_patterns:
            unseen = [key for key in unseen if not self.reject(key)]

        allowed = unseen
        if unseen and len(unseen) > self.remaining:
            self.exhausted = True
            if self.on_exhausted == "raise":
                raise BudgetExhausted(
                    f"{self.unique_evals} unique evaluations used; {len(unseen)} more would "
                    f"exceed the budget of {self.max_unique_evals}"
                )

            allowed = sorted(unseen)[: self.remaining]

        if allowed:
            fresh = list(self._score_fn(allowed))
            if len(fresh) != len(allowed):
                raise RuntimeError(
                    f"scoring function returned {len(fresh)} scores for {len(allowed)} molecules"
                )
            for key, score in zip(allowed, fresh):
                self.mol_buffer[key] = (float(score), len(self.mol_buffer) + 1)
            self._record_checkpoints()

        out = []
        for key in canon:
            if key is None:
                out.append(self.floor_score)
                continue
            record = self.mol_buffer.get(key)
            out.append(self.floor_score if record is None else record[0])
        return out

    def auc(self, top_n: int, finish: bool = True) -> float:
        return top_auc(
            self.metric_buffer(), top_n, finish, self.freq_log, self.max_unique_evals
        )

    def metrics(self, finish: bool = True) -> Dict[str, float]:
        "The four PMO headline numbers plus budget accounting, on reference scores."
        return {
            "auc_top1": self.auc(1, finish),
            "auc_top10": self.auc(10, finish),
            "auc_top100": self.auc(100, finish),
            "top1": self._mean_top(1),
            "top10": self._mean_top(10),
            "top100": self._mean_top(100),
            "unique_evals": float(self.unique_evals),
            "max_unique_evals": float(self.max_unique_evals),
            "stale_generations": float(self._stale_generations),
            "barren_generations": float(self._barren_generations),
            "rejected_unique": float(self.n_rejected_unique),
            "rejected_calls": float(self.n_rejected_calls),
        }

    def live_score(self, smiles: str) -> Optional[float]:
        "The objective-in-force score for one molecule, or None if never evaluated."
        record = self.mol_buffer.get(smiles)
        return None if record is None else record[0]

    def best(self, n: int = 100) -> List[Tuple[str, float]]:
        "Top-`n` molecules ever scored by *reference* score. Evaluated downstream."
        scored = [
            (smiles, self.reference.get(smiles, live))
            for smiles, (live, _) in self.mol_buffer.items()
        ]
        scored.sort(key=lambda kv: (-kv[1], kv[0]))
        return scored[:n]

    def best_live(self, n: int = 100) -> List[Tuple[str, float]]:
        "Return the top-n molecules under the current live objective."
        scored = [(smiles, live) for smiles, (live, _) in self.mol_buffer.items()]
        scored.sort(key=lambda kv: (-kv[1], kv[0]))
        return scored[:n]
