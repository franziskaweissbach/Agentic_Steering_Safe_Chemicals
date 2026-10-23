import pytest

from agentic_ga.agent.digest import (
    DigestBuilder,
    SAMPLE_SIZE,
    maxmin_pick,
    shannon_entropy,
)
from agentic_ga.ga.selection import diverse_selection, elitist_selection


def _digest(port, rounds=3):
    builder = DigestBuilder()
    digest = None
    for index in range(rounds):
        port.set_round(index)
        port.advance_ga(2)
        digest = builder.build(
            port.get_population(), port.get_state(), port.get_scoring_config()
        )
    return digest


def test_digest_is_deterministic_for_a_fixed_population(port_factory):
    port = port_factory()
    port.advance_ga(3)
    builder_a, builder_b = DigestBuilder(), DigestBuilder()
    population, state, config = (
        port.get_population(),
        port.get_state(),
        port.get_scoring_config(),
    )
    assert (
        builder_a.build(population, state, config).render()
        == builder_b.build(population, state, config).render()
    )


def test_digest_stays_within_its_measured_size_budget(port_factory):
    port = port_factory(population_size=120, offspring_size=70, max_unique_evals=1500)
    digest = _digest(port, rounds=3)
    report = digest.size_report()
    assert report["molecules_in_sample"] <= SAMPLE_SIZE
    assert report["chars_total"] < 5000, report
    assert report["chars_aggregate"] < 1600, report


def test_digest_reports_every_designed_block(port_factory):
    text = _digest(port_factory(), rounds=3).render()
    for block in (
        "budget",
        "score ",
        "trend",
        "contrib",
        "props",
        "scaffolds",
        "alerts",
        "explore",
        "--- id|",
    ):
        assert block in text, f"missing digest block: {block}"


def test_contribution_shares_sum_to_one(port_factory):
    contributions = _digest(port_factory()).contributions()
    assert contributions
    assert sum(share for _, share in contributions.values()) == pytest.approx(1.0)


def test_sample_includes_the_extreme_of_each_objective(port_factory):
    port = port_factory(population_size=60, offspring_size=40, max_unique_evals=900)
    digest = _digest(port, rounds=3)
    for prop in ("Prob RB", "BDE", "IP", "LogKow", "SAScore"):
        values = [m.breakdown.get(prop, -1.0) for m in digest.molecules]
        sampled = [digest.molecules[i].breakdown.get(prop, -1.0) for i in digest.sample]
        assert max(sampled) == pytest.approx(
            max(values)
        ), f"the {prop} extreme is not visible in the sample"


def test_drilldown_is_hard_truncated(port_factory):
    port = port_factory(population_size=120, offspring_size=70, max_unique_evals=1500)
    digest = _digest(port, rounds=3)
    text = digest.query(order_by="score", limit=999)
    rows = [line for line in text.splitlines() if line and line[0].isdigit()]
    assert (
        len(rows) <= 20
    ), "an unbounded drill-down turns the digest back into a raw dump"
    assert "refine your query" in text


def test_drilldown_filters_by_scaffold_label(port_factory):
    digest = _digest(port_factory(), rounds=3)
    label = "S1"
    text = digest.query(order_by="score", scaffold=label)
    rows = [line for line in text.splitlines() if line and line[0].isdigit()]
    assert rows, "S1 is the most common scaffold and must match at least one row"
    assert all(row.rstrip().split("|")[-2] == label for row in rows)


def test_trend_carries_across_rounds(port_factory):
    port = port_factory()
    builder = DigestBuilder()
    for index in range(4):
        port.set_round(index)
        port.advance_ga(1)
        digest = builder.build(port.get_population(), port.get_state())
    assert len(digest.history) == 4
    assert (
        digest.render().count("/") >= 4
    ), "the trend line must show one entry per round"


def test_shannon_entropy_edges():
    assert shannon_entropy([10]) == 0.0
    assert shannon_entropy([1, 1]) == pytest.approx(1.0)
    assert shannon_entropy([]) == 0.0


PAIRS = [
    (0.9, "Oc1ccccc1"),
    (0.8, "Cc1ccc(O)cc1"),
    (0.7, "CCc1ccc(O)cc1"),
    (0.6, "CCCc1ccc(O)cc1"),
    (0.5, "Oc1ccc(O)cc1"),
    (0.4, "OCCCCCCCCO"),
    (0.3, "c1ccc2[nH]ccc2c1"),
    (0.2, "C1CCCCC1"),
]


def test_elitist_selection_is_nlargest_with_a_tie_break():
    assert elitist_selection(3, PAIRS) == [
        (0.9, "Oc1ccccc1"),
        (0.8, "Cc1ccc(O)cc1"),
        (0.7, "CCc1ccc(O)cc1"),
    ]
    tied = [(1.0, "CCO"), (1.0, "CCC"), (1.0, "CCN")]
    assert [s for _, s in elitist_selection(3, tied)] == ["CCC", "CCN", "CCO"]


def test_both_selectors_fill_the_population_and_deduplicate():
    duplicated = PAIRS + PAIRS
    for selector in (elitist_selection, diverse_selection):
        chosen = selector(5, duplicated)
        assert len(chosen) == 5
        assert len({s for _, s in chosen}) == 5


def test_diverse_selection_keeps_the_elite_so_pressure_is_not_lost():
    chosen = diverse_selection(4, PAIRS, frac_elite=0.5)
    assert (0.9, "Oc1ccccc1") in chosen, "the best molecule must always survive"
    assert len([c for c in chosen if c[0] >= 0.8]) >= 2


_SERIES = [(0.90 - 0.01 * i, "C" * (i + 1) + "c1ccc(O)cc1") for i in range(14)]
_DISTINCT = [
    (0.62, "Oc1ccc2ccccc2c1"),
    (0.61, "Oc1cccc2[nH]ccc12"),
    (0.60, "Oc1ccc(S(=O)(=O)N)cc1"),
    (0.59, "Oc1ccc(-c2ccccn2)cc1"),
    (0.58, "Oc1ccc2OCCOc2c1"),
    (0.57, "Oc1ccc(C2CC2)cc1"),
]
CONVERGED = _SERIES + _DISTINCT


def test_diverse_selection_raises_the_minimum_pairwise_distance():
    from rdkit import DataStructs

    from agentic_ga.ga.selection import fingerprint

    def min_distance(chosen):
        fps = [fingerprint(s) for _, s in chosen]
        pairs = [(i, j) for i in range(len(fps)) for j in range(i + 1, len(fps))]
        return min(
            1.0 - DataStructs.TanimotoSimilarity(fps[i], fps[j]) for i, j in pairs
        )

    assert min_distance(diverse_selection(8, CONVERGED, frac_elite=0.5)) > min_distance(
        elitist_selection(8, CONVERGED)
    )


def test_diverse_selection_does_not_sacrifice_the_top_score():
    diverse = diverse_selection(8, CONVERGED, frac_elite=0.5)
    elite = elitist_selection(8, CONVERGED)
    assert max(s for s, _ in diverse) == max(s for s, _ in elite)
    assert (
        len([c for c in diverse if c in elite]) >= 4
    ), "half the slots stay score-elitist"


def test_diverse_selection_is_deterministic():
    assert diverse_selection(5, PAIRS) == diverse_selection(5, list(reversed(PAIRS)))


def test_diverse_selection_returns_a_sorted_list():
    chosen = diverse_selection(5, PAIRS)
    assert [s for s, _ in chosen] == sorted((s for s, _ in chosen), reverse=True)


def test_quality_gate_keeps_diversity_picks_from_being_garbage():
    gated = diverse_selection(4, PAIRS, frac_elite=0.5, min_quality_ratio=0.5)
    ungated = diverse_selection(4, PAIRS, frac_elite=0.5, min_quality_ratio=0.0)
    mean_gated = sum(s for s, _ in gated) / len(gated)
    mean_ungated = sum(s for s, _ in ungated) / len(ungated)
    assert mean_gated >= mean_ungated


def test_maxmin_pick_is_deterministic_and_bounded():
    from agentic_ga.ga.selection import fingerprint

    fps = [fingerprint(s) for _, s in PAIRS]
    first = maxmin_pick(fps, list(range(len(fps))), 3, [0])
    assert first == maxmin_pick(fps, list(range(len(fps))), 3, [0])
    assert len(first) == 3 and 0 not in first


def test_similarity_adds_a_column_and_ranks_the_query_molecule_first(port_factory):
    port = port_factory()
    port.advance_ga(2)
    digest = DigestBuilder().build(
        port.get_population(), port.get_state(), port.get_scoring_config()
    )
    target = digest.molecules[0].smiles

    text = digest.query(order_by="similarity", similar_to=target, limit=5)
    lines = text.splitlines()
    assert lines[0].endswith("|Sim")

    assert lines[1].split("|")[1] == target
    assert float(lines[1].split("|")[-1]) == pytest.approx(1.0)


def test_similarity_is_absent_unless_it_was_asked_for(port_factory):
    port = port_factory()
    port.advance_ga(2)
    digest = DigestBuilder().build(
        port.get_population(), port.get_state(), port.get_scoring_config()
    )
    assert "|Sim" not in digest.render()
    assert not digest.query(order_by="score", limit=3).splitlines()[0].endswith("|Sim")


def test_ascending_similarity_gives_the_least_similar_molecules(port_factory):
    port = port_factory()
    port.advance_ga(2)
    digest = DigestBuilder().build(
        port.get_population(), port.get_state(), port.get_scoring_config()
    )
    target = digest.molecules[0].smiles

    def column(ascending):
        rows = digest.query(
            order_by="similarity", similar_to=target, limit=5, ascending=ascending
        ).splitlines()[1:]
        return [float(r.split("|")[-1]) for r in rows if not r.startswith("(")]

    nearest, furthest = column(False), column(True)
    assert nearest == sorted(nearest, reverse=True)
    assert furthest == sorted(furthest)
    assert max(furthest) <= max(nearest)


def test_similarity_composes_with_the_other_filters(port_factory):
    port = port_factory()
    port.advance_ga(2)
    digest = DigestBuilder().build(
        port.get_population(), port.get_state(), port.get_scoring_config()
    )
    scaffold = f"S{1}"
    text = digest.query(
        order_by="similarity", similar_to="Oc1ccccc1", scaffold=scaffold, limit=20
    )
    if text != "(no molecules match)":
        wanted = digest.ranked_scaffolds[0][0]
        for row in text.splitlines()[1:]:
            if row.startswith("("):
                continue
            index = next(
                i
                for i, m in enumerate(digest.molecules)
                if m.smiles == row.split("|")[1]
            )
            assert digest.scaffolds[index] == wanted


def test_a_bad_similarity_query_is_reported_not_raised(port_factory):
    port = port_factory()
    port.advance_ga(2)
    digest = DigestBuilder().build(
        port.get_population(), port.get_state(), port.get_scoring_config()
    )

    assert "not a valid SMILES" in digest.query(
        order_by="score", similar_to="not-a-molecule"
    )
    assert "needs a similar_to" in digest.query(order_by="similarity")


def test_the_drill_down_stays_truncated_with_similarity_on(port_factory):
    port = port_factory(population_size=120, offspring_size=70, max_unique_evals=1500)
    port.advance_ga(3)
    digest = DigestBuilder().build(
        port.get_population(), port.get_state(), port.get_scoring_config()
    )
    rows = digest.query(
        order_by="similarity", similar_to="Oc1ccccc1", limit=999
    ).splitlines()
    assert len([r for r in rows[1:] if not r.startswith("(")]) <= 20


import math  # noqa: E402

from rdkit import DataStructs  # noqa: E402

from agentic_ga.agent import similarity as sim  # noqa: E402


def _digest_of(smiles):
    from agentic_ga.ga.port import Molecule

    molecules = [
        Molecule(smiles=s, score=0.5, properties={}, breakdown={}, alerts=[])
        for s in smiles
    ]
    return DigestBuilder().build(molecules, {"round": 0})


_MONOPHENOLS = [
    "Oc1ccccc1C(C)(C)C",
    "Oc1ccccc1CCCCCC",
    "Oc1ccccc1C(=O)OCC",
    "Oc1ccccc1CCN(C)C",
    "Oc1ccccc1OCCOCC",
    "Oc1ccccc1C(F)(F)F",
    "Oc1ccccc1SCCCC",
    "Oc1ccccc1CC=CCC",
    "Oc1ccccc1C(C)CC(C)C",
    "Oc1ccccc1CCCCCCCCC",
    "Oc1ccccc1N(CC)CC",
    "Oc1ccccc1C#CCC",
]


def _old_mean_nn_distance(fps):
    valid = [f for f in fps if f is not None]
    if len(valid) < 2:
        return float("nan")
    total = 0.0
    for i, fp in enumerate(valid):
        others = DataStructs.BulkTanimotoSimilarity(
            fp, [f for j, f in enumerate(valid) if j != i]
        )
        total += 1.0 - max(others)
    return total / len(valid)


@pytest.mark.parametrize(
    "population",
    [
        _MONOPHENOLS,
        _MONOPHENOLS[:2],
        _MONOPHENOLS + ["not-a-smiles"],
        ["Oc1ccccc1"],
        [],
    ],
)
def test_mean_nn_distance_is_bit_identical_to_the_definition_it_replaced(population):
    old = _old_mean_nn_distance(sim.fingerprints(population))
    distances, n = sim.condensed_distances(sim.fingerprints(population))
    new = sim.mean_nn_distance(distances, n)
    if old != old:
        assert new != new
    else:
        assert new == old


def test_the_condensed_matrix_indexes_the_pairs_it_claims_to():
    fps = [f for f in sim.fingerprints(_MONOPHENOLS) if f is not None]
    distances, n = sim.condensed_distances(sim.fingerprints(_MONOPHENOLS))
    for i in range(n):
        for j in range(i):
            direct = 1.0 - DataStructs.TanimotoSimilarity(fps[i], fps[j])
            assert sim._pair(distances, i, j) == direct


def test_clusters_separate_a_monophenol_series_that_murcko_collapses_to_one():
    assert len({sim.murcko(s) for s in _MONOPHENOLS}) == 1
    assert sim.shannon_entropy([len(_MONOPHENOLS)]) == 0.0

    distances, n = sim.condensed_distances(sim.fingerprints(_MONOPHENOLS))
    stats = sim.cluster_stats(distances, n, cutoff=0.35)
    assert stats.n_clusters > 1
    assert stats.entropy > 1.0
    assert stats.largest_share < 1.0


def test_cluster_entropy_is_the_shannon_entropy_of_the_cluster_sizes():
    distances, n = sim.condensed_distances(sim.fingerprints(_MONOPHENOLS))
    sizes = sim.cluster_sizes(distances, n, cutoff=0.35)
    stats = sim.cluster_stats(distances, n, cutoff=0.35)
    assert sum(sizes) == n
    assert stats.entropy == sim.shannon_entropy(sizes)
    assert stats.evenness == pytest.approx(stats.entropy / math.log2(n))
    assert stats.effective_chemotypes == pytest.approx(2.0**stats.entropy)


def test_evenness_is_suppressed_on_populations_too_small_to_mean_anything():
    small = _MONOPHENOLS[:4]
    distances, n = sim.condensed_distances(sim.fingerprints(small))
    assert n < sim.MIN_MOLECULES_FOR_EVENNESS
    assert sim.cluster_stats(distances, n, 0.35).evenness == 0.0


def test_entropy_never_renders_as_negative_zero():
    assert math.copysign(1.0, sim.shannon_entropy([100])) == 1.0
    assert f"{sim.shannon_entropy([100]):.2f}" == "0.00"


def test_the_digest_reports_both_the_scaffold_and_the_cluster_view():
    text = _digest_of(_MONOPHENOLS).render()
    assert "scaffolds n=" in text and " H=" in text
    assert "clusters n=" in text and "even " in text and "Butina ECFP4" in text
    assert "meanPairDist" in text and "dHc" in text


def test_the_digest_performs_exactly_one_pairwise_sweep(monkeypatch):

    calls = {"n": 0}
    real = sim.condensed_distances

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr("agentic_ga.agent.digest.condensed_distances", counting)
    _digest_of(_MONOPHENOLS * 3).render()
    assert (
        calls["n"] == 1
    ), "the digest must derive nn-distance, clusters and spread from one sweep"


def test_cluster_stats_are_deterministic_for_a_fixed_population():
    first = _digest_of(_MONOPHENOLS).stats
    second = _digest_of(_MONOPHENOLS).stats
    assert (first.n_clusters, first.cluster_entropy) == (
        second.n_clusters,
        second.cluster_entropy,
    )


def _sample_pop(n=120):
    from agentic_ga.agent.digest import PROPS
    from agentic_ga.ga.port import Molecule

    out = []
    for i in range(n):
        breakdown = {p: ((i * (j + 3)) % n) / n for j, p in enumerate(PROPS)}
        out.append(
            Molecule(
                smiles=_MONOPHENOLS[i % len(_MONOPHENOLS)]
                + "C" * (i // len(_MONOPHENOLS)),
                score=1.0 - i / (2 * n),
                properties={},
                breakdown=breakdown,
                alerts=(),
            )
        )
    return out


def test_the_sample_is_always_exactly_thirty_five_when_the_population_allows():
    from agentic_ga.agent.digest import SAMPLE_SIZE, sample_indices
    from agentic_ga.agent.similarity import fingerprints

    assert SAMPLE_SIZE == 35
    for n in (36, 60, 120, 200):
        mols = _sample_pop(n)
        picked = sample_indices(mols, fingerprints([m.smiles for m in mols]))
        assert len(picked) == SAMPLE_SIZE, f"population {n} gave {len(picked)}"
        assert len(set(picked)) == len(picked), "a molecule was selected twice"


def test_a_population_smaller_than_the_sample_returns_all_of_it():
    from agentic_ga.agent.digest import SAMPLE_SIZE, sample_indices
    from agentic_ga.agent.similarity import fingerprints

    for n in (1, 3, 20, 30, 34, 35):
        mols = _sample_pop(n)
        picked = sample_indices(mols, fingerprints([m.smiles for m in mols]))
        assert len(picked) == min(n, SAMPLE_SIZE), f"population {n} gave {len(picked)}"


def test_the_objective_extremes_always_contribute_ten_distinct_molecules():
    from agentic_ga.agent.digest import (
        N_DIVERSE,
        N_PER_OBJECTIVE,
        N_TOP,
        PROPS,
        sample_indices,
    )
    from agentic_ga.agent.similarity import fingerprints

    mols = _sample_pop(120)
    order = sorted(
        range(len(mols)), key=lambda i: (-(mols[i].score or -1e9), mols[i].smiles)
    )
    picked = sample_indices(mols, fingerprints([m.smiles for m in mols]))

    from_top = len(set(order[:N_TOP]) & set(picked))
    assert from_top == N_TOP

    assert len(picked) - N_TOP - N_DIVERSE == N_PER_OBJECTIVE * len(PROPS) == 10


def test_the_diversity_gate_falls_back_rather_than_shrinking_the_sample():
    from agentic_ga.agent.digest import SAMPLE_SIZE, sample_indices
    from agentic_ga.agent.similarity import fingerprints

    mols = _sample_pop(40)
    picked = sample_indices(mols, fingerprints([m.smiles for m in mols]))
    assert len(picked) == SAMPLE_SIZE
