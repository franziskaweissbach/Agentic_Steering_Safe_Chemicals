"Deterministic population summaries for the model tiers."

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rdkit import DataStructs, RDLogger

from agentic_ga.ga.port import Molecule
from .similarity import (  # noqa: F401  # re-exported for digest consumers
    ClusterStats,
    cluster_stats,
    condensed_distances,
    fingerprint,
    fingerprints,
    mean_nn_distance,
    mean_pairwise_distance,
    murcko,
    shannon_entropy,
)

RDLogger.DisableLog("rdApp.*")


CLUSTER_CUTOFF = 0.35

PROPS = ("Prob RB", "SAScore", "BDE", "IP", "LogKow")
SHORT = {
    "Prob RB": "PRB",
    "SAScore": "SAS",
    "BDE": "BDE",
    "IP": "IP",
    "LogKow": "LogKow",
}

TREND_ROUNDS = 6


SAMPLE_SIZE = 35
N_TOP = 15
N_DIVERSE = 10
N_PER_OBJECTIVE = 2
DRILLDOWN_ROWS = 20


def header_line(with_similarity: bool = False) -> str:
    "The row header. One definition, so `render`, `query` and `size_report` cannot drift."
    header = "--- id|SMILES|Score|" + "|".join(SHORT[p] for p in PROPS) + "|Scf|Alerts"
    return header + "|Sim" if with_similarity else header


def _quantile(values: Sequence[float], q: float) -> float:
    "Linear-interpolation quantile. Avoids a numpy round-trip per digest line."
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    low = int(math.floor(pos))
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def maxmin_pick(
    fps: Sequence[Any], pool: Sequence[int], k: int, already: Sequence[int]
) -> List[int]:
    "Greedy MaxMin diversity pick over indices, deterministic on ties (lowest index)."
    chosen = list(already)
    picks: List[int] = []
    pool = [i for i in pool if i not in set(chosen)]

    min_dist: Dict[int, float] = {}
    for i in pool:
        if fps[i] is None:
            min_dist[i] = -1.0
            continue
        refs = [fps[j] for j in chosen if fps[j] is not None]
        if not refs:
            min_dist[i] = 1.0
            continue
        min_dist[i] = 1.0 - max(DataStructs.BulkTanimotoSimilarity(fps[i], refs))

    remaining = list(pool)
    while remaining and len(picks) < k:
        remaining.sort(key=lambda i: (-min_dist[i], i))
        best = remaining.pop(0)
        picks.append(best)
        if fps[best] is None:
            continue
        for i in remaining:
            if fps[i] is None:
                continue
            d = 1.0 - DataStructs.TanimotoSimilarity(fps[i], fps[best])
            if d < min_dist[i]:
                min_dist[i] = d
    return picks


def sample_indices(
    molecules: Sequence[Molecule], fps: Sequence[Any], size: int = SAMPLE_SIZE
) -> List[int]:
    "Which molecules go in the digest, and why each group is there."
    order = sorted(
        range(len(molecules)),
        key=lambda i: (
            -(molecules[i].score if molecules[i].score is not None else -1e9),
            molecules[i].smiles,
        ),
    )

    selected: List[int] = []
    seen = set()

    def take(indices: Sequence[int], limit: Optional[int] = None) -> None:
        added = 0
        for i in indices:
            if len(selected) >= size or (limit is not None and added >= limit):
                return
            if i not in seen:
                seen.add(i)
                selected.append(i)
                added += 1

    take(order[:N_TOP])

    for prop in PROPS:
        ranked = sorted(
            range(len(molecules)),
            key=lambda i: (
                -(molecules[i].breakdown.get(prop, -1.0)),
                molecules[i].smiles,
            ),
        )

        take(ranked, limit=N_PER_OBJECTIVE)

    remaining = min(N_DIVERSE, size - len(selected))
    if remaining > 0:
        scores = [m.score for m in molecules if m.score is not None]
        median = _quantile(scores, 0.5) if scores else 0.0
        above = [i for i in order if (molecules[i].score or -1e9) >= median]

        pool = (
            above
            if len(above) - len(set(above) & set(selected)) >= remaining
            else order
        )
        take(maxmin_pick(fps, pool, remaining, selected))

    return selected


@dataclass
class RoundStats:
    "The numbers one round contributes to the trend, kept so the digest is stateful."

    round: int
    median: float
    best: float
    unique_scaffolds: int
    entropy: float
    nn_distance: float

    n_clusters: int = 0
    cluster_entropy: float = 0.0
    cluster_evenness: float = 0.0
    largest_cluster_share: float = 0.0
    mean_pair_distance: float = float("nan")
    cluster_cutoff: float = CLUSTER_CUTOFF


@dataclass
class DigestBuilder:
    "Builds successive digests, carrying the history the trend and diff lines need."

    history: List[RoundStats] = field(default_factory=list)
    cluster_cutoff: float = CLUSTER_CUTOFF
    _previous_smiles: set = field(default_factory=set)
    _previous_scaffolds: set = field(default_factory=set)

    def build(
        self,
        molecules: Sequence[Molecule],
        state: Dict[str, Any],
        config: Optional[Dict[str, Any]] = None,
        sample_size: int = SAMPLE_SIZE,
    ) -> "Digest":
        scored = [m for m in molecules if m.score is not None]
        hard_fails = sum(1 for m in molecules if m.is_hard_fail)
        smiles = [m.smiles for m in molecules]
        fps = fingerprints(smiles)

        scaffolds = [murcko(s) for s in smiles]
        counts: Dict[str, int] = {}
        for scaffold in scaffolds:
            counts[scaffold] = counts.get(scaffold, 0) + 1
        ranked_scaffolds = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))

        entropy = shannon_entropy([c for _, c in ranked_scaffolds])
        scores = [m.score for m in scored]

        distances, n_valid = condensed_distances(fps)
        nn = mean_nn_distance(distances, n_valid)
        clusters = cluster_stats(distances, n_valid, self.cluster_cutoff)

        stats = RoundStats(
            round=state.get("round", len(self.history)),
            median=_quantile(scores, 0.5) if scores else float("nan"),
            best=max(scores) if scores else float("nan"),
            unique_scaffolds=len(counts),
            entropy=entropy,
            nn_distance=nn,
            n_clusters=clusters.n_clusters,
            cluster_entropy=clusters.entropy,
            cluster_evenness=clusters.evenness,
            largest_cluster_share=clusters.largest_share,
            mean_pair_distance=mean_pairwise_distance(distances),
            cluster_cutoff=self.cluster_cutoff,
        )

        current_smiles = set(smiles)
        current_scaffolds = set(counts)
        diff = {
            "new_molecules": (
                len(current_smiles - self._previous_smiles)
                if self._previous_smiles
                else 0
            ),
            "new_scaffolds": (
                len(current_scaffolds - self._previous_scaffolds)
                if self._previous_scaffolds
                else 0
            ),
            "lost_scaffolds": (
                len(self._previous_scaffolds - current_scaffolds)
                if self._previous_scaffolds
                else 0
            ),
        }

        digest = Digest(
            state=dict(state),
            stats=stats,
            history=list(self.history) + [stats],
            molecules=list(molecules),
            fps=fps,
            scaffolds=scaffolds,
            ranked_scaffolds=ranked_scaffolds,
            hard_fails=hard_fails,
            diff=diff,
            sample=sample_indices(molecules, fps, sample_size),
            config=dict(config or {}),
        )

        self.history.append(stats)
        self._previous_smiles = current_smiles
        self._previous_scaffolds = current_scaffolds
        return digest


@dataclass
class Digest:
    state: Dict[str, Any]
    stats: RoundStats
    history: List[RoundStats]
    molecules: List[Molecule]
    fps: List[Any]
    scaffolds: List[str]
    ranked_scaffolds: List[Tuple[str, int]]
    hard_fails: int
    diff: Dict[str, int]
    sample: List[int]
    config: Dict[str, Any] = field(default_factory=dict)

    def contributions(self) -> Dict[str, Tuple[float, float]]:
        "Per-objective (mean scaled contribution, share of total). Shares sum to 1."
        scored = [m for m in self.molecules if m.breakdown]
        if not scored:
            return {}
        means = {}
        for prop in PROPS:
            values = [m.breakdown[prop] for m in scored if prop in m.breakdown]
            means[prop] = sum(values) / len(values) if values else 0.0
        total = sum(means.values()) or 1.0
        return {prop: (mean, mean / total) for prop, mean in means.items()}

    def property_summary(self) -> Dict[str, Tuple[float, float, float]]:
        out = {}
        for prop in PROPS:
            values = [
                m.properties[prop] for m in self.molecules if prop in m.properties
            ]
            if values:
                out[prop] = (
                    _quantile(values, 0.5),
                    _quantile(values, 0.1),
                    _quantile(values, 0.9),
                )
        return out

    def alert_incidence(self) -> Tuple[Dict[str, int], float]:
        counts: Dict[str, int] = {}
        flagged = 0
        for molecule in self.molecules:
            if molecule.alerts:
                flagged += 1
            for alert in molecule.alerts:
                counts[alert] = counts.get(alert, 0) + 1
        rate = flagged / len(self.molecules) if self.molecules else 0.0
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))), rate

    def render(self, sample: bool = True) -> str:
        lines: List[str] = []
        state = self.state
        used, cap = state.get("unique_evals", 0), state.get("max_unique_evals", 0)
        pct = f"{100 * used / cap:.0f}%" if cap else "?"
        lines.append(
            f"R{state.get('round', 0)} gen{state.get('generation', 0)} "
            f"budget {used}/{cap} ({pct}) | pop {len(self.molecules)} "
            f"hardfail {self.hard_fails}"
        )

        scores = [m.score for m in self.molecules if m.score is not None]
        if scores:
            lines.append(
                f"score  min {min(scores):.3f} p25 {_quantile(scores, .25):.3f} "
                f"med {_quantile(scores, .5):.3f} p75 {_quantile(scores, .75):.3f} "
                f"max {max(scores):.3f}"
            )
        trend = self.history[-TREND_ROUNDS:]
        lines.append(
            "trend  (med,max) "
            + " ".join(f"{s.median:.3f}/{s.best:.3f}" for s in trend)
        )

        contrib = self.contributions()
        if contrib:
            lines.append(
                "contrib(mean,%) "
                + " ".join(
                    f"{SHORT[p]} {mean:.2f}/{100 * share:.0f}"
                    for p, (mean, share) in contrib.items()
                )
            )

        props = self.property_summary()
        if props:
            lines.append(
                "props(med[p10,p90]) "
                + " ".join(
                    f"{SHORT[p]} {med:.2f}[{p10:.2f},{p90:.2f}]"
                    for p, (med, p10, p90) in props.items()
                )
            )

        top_scaffolds = self.ranked_scaffolds[:N_TOP]
        lines.append(
            f"scaffolds n={len(self.ranked_scaffolds)} H={self.stats.entropy:.2f} | "
            + " ".join(f"S{i + 1}:{c}" for i, (_, c) in enumerate(top_scaffolds))
        )
        for i, (scaffold, count) in enumerate(top_scaffolds):
            lines.append(f"  S{i + 1} x{count} {scaffold[:48] or '(acyclic)'}")

        lines.append(
            f"clusters n={self.stats.n_clusters} H={self.stats.cluster_entropy:.2f} "
            f"even {self.stats.cluster_evenness:.2f} top {self.stats.largest_cluster_share:.0%} "
            f"(Butina ECFP4 d<{self.stats.cluster_cutoff:.2f})"
        )

        alerts, rate = self.alert_incidence()
        if alerts:
            shown = " ".join(
                f"{name}:{count}" for name, count in list(alerts.items())[:6]
            )
            lines.append(f"alerts {shown} | flagged {rate:.0%}")
        else:
            lines.append(f"alerts none | flagged {rate:.0%}")

        previous = (
            self.history[-2].nn_distance if len(self.history) > 1 else float("nan")
        )
        delta_h = (
            (self.stats.entropy - self.history[-2].entropy)
            if len(self.history) > 1
            else 0.0
        )

        delta_hc = (
            (self.stats.cluster_entropy - self.history[-2].cluster_entropy)
            if len(self.history) > 1
            else 0.0
        )
        lines.append(
            f"explore meanNNdist {self.stats.nn_distance:.3f} (prev {previous:.3f}) "
            f"meanPairDist {self.stats.mean_pair_distance:.3f} "
            f"newMols +{self.diff['new_molecules']} "
            f"scaffolds +{self.diff['new_scaffolds']} -{self.diff['lost_scaffolds']} "
            f"dH {delta_h:+.2f} dHc {delta_hc:+.2f}"
        )

        if sample:
            lines.append(header_line())
            lines.extend(self.sample_rows())
        return "\n".join(lines)

    def sample_rows(
        self,
        indices: Optional[Sequence[int]] = None,
        similarity: Optional[Dict[int, float]] = None,
    ) -> List[str]:
        "Render rows for `indices` (the digest sample by default)."
        chosen = self.sample if indices is None else list(indices)
        scaffold_index = {
            scaffold: i + 1 for i, (scaffold, _) in enumerate(self.ranked_scaffolds)
        }
        rows = []
        for n, i in enumerate(chosen, 1):
            molecule = self.molecules[i]
            props = molecule.properties
            cells = []
            for prop in PROPS:
                value = props.get(prop)
                if value is None:
                    cells.append("-")
                elif prop in ("BDE", "IP"):
                    cells.append(f"{value:.0f}")
                else:
                    cells.append(f"{value:.2f}")
            alerts = ",".join(molecule.alerts) if molecule.alerts else "-"
            score = "-" if molecule.score is None else f"{molecule.score:.3f}"
            row = (
                f"{n}|{molecule.smiles}|{score}|"
                + "|".join(cells)
                + f"|S{scaffold_index.get(self.scaffolds[i], 0)}|{alerts}"
            )
            if similarity is not None:
                value = similarity.get(i)
                row += f"|{'-' if value is None else f'{value:.3f}'}"
            rows.append(row)
        return rows

    def similarity_to(self, smiles: str) -> Optional[Dict[int, float]]:
        "Tanimoto similarity of every population member to `smiles`, by index."
        query_fp = fingerprint(smiles)
        if query_fp is None:
            return None
        valid = [(i, fp) for i, fp in enumerate(self.fps) if fp is not None]
        scores = (
            DataStructs.BulkTanimotoSimilarity(query_fp, [fp for _, fp in valid])
            if valid
            else []
        )
        out: Dict[int, Optional[float]] = {i: None for i in range(len(self.molecules))}
        for (i, _), value in zip(valid, scores):
            out[i] = float(value)
        return out

    def query(
        self,
        order_by: str = "score",
        ascending: bool = False,
        scaffold: Optional[str] = None,
        has_alert: Optional[bool] = None,
        limit: int = DRILLDOWN_ROWS,
        similar_to: Optional[str] = None,
    ) -> str:
        "Bounded drill-down."
        limit = max(1, min(limit, DRILLDOWN_ROWS))
        indices = list(range(len(self.molecules)))

        similarity: Optional[Dict[int, float]] = None
        if similar_to:
            similarity = self.similarity_to(similar_to)
            if similarity is None:
                return (
                    f"{similar_to!r} is not a valid SMILES, so no similarity could be "
                    f"computed; nothing was returned"
                )
        if order_by == "similarity" and similarity is None:
            return (
                "order_by='similarity' needs a similar_to molecule to measure against; "
                "supply similar_to and try again"
            )

        if scaffold is not None:
            wanted = scaffold
            if wanted.startswith("S") and wanted[1:].isdigit():
                rank = int(wanted[1:]) - 1
                wanted = (
                    self.ranked_scaffolds[rank][0]
                    if 0 <= rank < len(self.ranked_scaffolds)
                    else None
                )
            indices = [i for i in indices if self.scaffolds[i] == wanted]
        if has_alert is not None:
            indices = [
                i for i in indices if bool(self.molecules[i].alerts) == has_alert
            ]

        def key(i: int):
            molecule = self.molecules[i]
            if order_by == "similarity":

                value = similarity.get(i)
                value = -1e9 if value is None else value
            elif order_by == "score":
                value = molecule.score if molecule.score is not None else -1e9
            elif order_by in PROPS:
                value = molecule.properties.get(order_by, -1e9)
            elif order_by in {f"d_{p}" for p in PROPS}:
                value = molecule.breakdown.get(order_by[2:], -1e9)
            else:
                value = molecule.score if molecule.score is not None else -1e9
            return (value if ascending else -value, molecule.smiles)

        indices.sort(key=key)
        head, extra = indices[:limit], max(0, len(indices) - limit)
        rows = self.sample_rows(head, similarity=similarity)

        if extra:
            rows.append(f"({extra} more; refine your query)")
        return (
            "\n".join([header_line(with_similarity=similarity is not None)] + rows)
            if rows
            else "(no molecules match)"
        )

    def size_report(self) -> Dict[str, int]:
        "Characters and lines, split aggregate vs. sample. Feeds the token accounting."
        text = self.render()
        marker = "--- id|"
        body = text.split(marker)[0]
        sample = text[text.index(marker) :] if marker in text else ""
        return {
            "chars_total": len(text),
            "chars_aggregate": len(body),
            "chars_sample": len(sample),
            "lines": text.count("\n") + 1,
            "molecules_in_sample": len(self.sample),
        }
