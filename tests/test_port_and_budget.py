import json

import pytest

from agentic_ga.ga.inproc import InProcessGA
from agentic_ga.agent.budget import BudgetExhausted, OracleBuffer, top_auc
from agentic_ga.agent.digest import DigestBuilder
from agentic_ga.ga.port import ConfigPatch, PopulationPort


def test_adapter_satisfies_the_port_protocol(port_factory):
    assert isinstance(port_factory(), PopulationPort)


def test_population_is_returned_best_first(port_factory):
    port = port_factory()
    port.advance_ga(2)
    scores = [m.score for m in port.get_population()]
    assert scores == sorted(scores, reverse=True)


def test_scoring_config_never_leaks_the_alert_patterns(port_factory):
    from agentic_ga.ga.inproc import default_config

    config = default_config(
        alerts=[{"name": "catechol", "pattern": "[OX2H]c1ccccc1[OX2H]"}]
    )
    exposed = port_factory(config=config).get_scoring_config()
    assert "alerts" not in exposed
    assert exposed["n_alerts"] == 1


def test_same_seed_reproduces_the_whole_trajectory(port_factory):
    def run():
        port = port_factory()
        port.advance_ga(4)
        return [
            (round(s, 8), sm) for s, sm in port.population
        ], port.buffer.unique_evals

    assert run() == run()


def test_different_seeds_diverge(port_factory):
    def run(seed):
        port = port_factory(seed=seed)
        port.advance_ga(4)
        return sorted(sm for _, sm in port.population)

    assert run(7) != run(8)


def test_advance_ga_continues_one_rng_stream(port_factory):
    port = port_factory()
    generations = []
    for _ in range(4):
        before = {s for _, s in port.population}
        port.advance_ga(1)
        generations.append(frozenset({s for _, s in port.population} - before))
    assert len(set(generations)) == len(generations), "each generation must be distinct"


def test_budget_is_a_hard_ceiling(port_factory):
    port = port_factory(max_unique_evals=200)
    port.advance_ga(30)
    assert port.buffer.unique_evals <= 200
    assert port.buffer.exhausted


def test_budget_counts_unique_canonical_molecules():
    calls = []

    def score(smiles_list):
        calls.append(list(smiles_list))
        return [1.0] * len(smiles_list)

    buffer = OracleBuffer(score, max_unique_evals=10, freq_log=5, patience=None)
    buffer(["Oc1ccccc1", "c1ccc(O)cc1", "CCO"])
    assert buffer.unique_evals == 2
    buffer(["Oc1ccccc1"])
    assert buffer.unique_evals == 2, "a repeat must not be charged"
    assert len(calls) == 1, "a repeat must not reach the scoring function"


def test_budget_raise_mode_does_not_spend_first():
    calls = []

    def score(smiles_list):
        calls.append(list(smiles_list))
        return [1.0] * len(smiles_list)

    buffer = OracleBuffer(
        score, max_unique_evals=1, patience=None, on_exhausted="raise"
    )
    with pytest.raises(BudgetExhausted):
        buffer(["Oc1ccccc1", "CCO"])
    assert calls == []


def test_floor_mode_spends_the_remainder_and_flags_exhaustion():
    buffer = OracleBuffer(lambda s: [1.0] * len(s), max_unique_evals=1, patience=None)
    scores = buffer(["Oc1ccccc1", "CCO"])
    assert buffer.unique_evals == 1
    assert buffer.exhausted
    assert (
        min(scores) == buffer.floor_score
    ), "the unaffordable molecule is floored, not scored"


def test_rescoring_after_an_objective_change_is_free(port_factory):
    port = port_factory()
    port.advance_ga(3)
    before = port.buffer.unique_evals
    port.update_scoring_config(ConfigPatch(weights={"BDE": 3.0}))
    assert port.buffer.unique_evals == before


def test_reference_score_is_frozen_against_reweighting(port_factory):
    port = port_factory()
    port.advance_ga(3)
    reference_before = dict(port.buffer.reference)
    metrics_before = port.buffer.metrics()

    port.update_scoring_config(ConfigPatch(weights={"BDE": 8.0, "Prob RB": 0.01}))

    assert (
        port.buffer.reference == reference_before
    ), "reference scores must never be revised"
    after = port.buffer.metrics()
    for key in ("auc_top1", "auc_top10", "top1", "top10"):
        assert after[key] == pytest.approx(
            metrics_before[key]
        ), f"{key} moved on a pure reweighting"


def test_live_score_does_change_so_the_ga_follows_the_new_objective(port_factory):
    port = port_factory()
    port.advance_ga(3)
    before = {k: v[0] for k, v in port.buffer.mol_buffer.items()}
    port.update_scoring_config(ConfigPatch(weights={"BDE": 8.0, "Prob RB": 0.01}))
    after = {k: v[0] for k, v in port.buffer.mol_buffer.items()}
    assert sum(1 for k in before if abs(before[k] - after[k]) > 1e-6) > 0


def test_call_indices_survive_rescoring(port_factory):
    port = port_factory()
    port.advance_ga(2)
    indices = {k: v[1] for k, v in port.buffer.mol_buffer.items()}
    port.update_scoring_config(ConfigPatch(weights={"IP": 4.0}))
    assert {k: v[1] for k, v in port.buffer.mol_buffer.items()} == indices


def test_top_auc_carries_the_final_value_forward_over_unspent_budget():
    buffer = {f"m{i}": (1.0, i + 1) for i in range(100)}
    spent = top_auc(buffer, top_n=10, finish=True, freq_log=100, max_oracle_calls=100)
    early = top_auc(buffer, top_n=10, finish=True, freq_log=100, max_oracle_calls=1000)

    assert spent == pytest.approx(0.5, abs=0.01)
    assert early == pytest.approx(0.95, abs=0.01)
    assert (
        early > spent
    ), "carry-forward must credit the unspent budget at the final value"


def test_top_auc_without_carry_forward_penalises_stopping_early():
    buffer = {f"m{i}": (1.0, i + 1) for i in range(100)}
    assert top_auc(buffer, 10, finish=False, freq_log=100, max_oracle_calls=1000) < 0.11


def test_top_auc_is_monotone_in_score():
    low = {f"m{i}": (0.2, i + 1) for i in range(200)}
    high = {f"m{i}": (0.9, i + 1) for i in range(200)}
    assert top_auc(high, 10, True, 100, 200) > top_auc(low, 10, True, 100, 200)


def test_patience_ticks_on_generations_not_on_evaluations():
    buffer = OracleBuffer(
        lambda s: [0.5] * len(s), max_unique_evals=1000, freq_log=10, patience=3
    )
    buffer([f"C{'C' * i}O" for i in range(150)])

    assert not buffer.out_of_patience
    assert buffer._stale_generations == 0, "evaluations must not tick patience"

    buffer.note_generation()
    assert buffer._stale_generations == 0, "the first check sets the baseline"

    for _ in range(3):
        buffer.note_generation()
    assert (
        buffer.out_of_patience
    ), "a flat top-100 over `patience` generations must stop the run"


def test_patience_follows_the_live_objective_not_the_frozen_one():
    buffer = OracleBuffer(
        lambda s: [0.5] * len(s), max_unique_evals=1000, freq_log=10, patience=3
    )
    buffer([f"C{'C' * i}O" for i in range(150)])
    buffer.set_reference({s: 0.5 for s in buffer.mol_buffer})

    for _ in range(4):
        buffer.note_generation()
    assert buffer.out_of_patience, "a flat live objective must converge"

    buffer.set_live({s: 0.99 for s in buffer.mol_buffer})
    buffer.note_generation()
    assert (
        not buffer.out_of_patience
    ), "real progress on the live objective must reset patience"

    assert buffer._mean_top(100) == pytest.approx(0.5)
    assert buffer._mean_top_live(100) == pytest.approx(0.99)


def test_an_objective_change_rescores_every_molecule_ever_evaluated(oracle):

    port = InProcessGA(
        starting_smiles=["Oc1ccccc1", "CCc1ccc(O)cc1", "Oc1ccc(C)cc1"],
        seed=1,
        population_size=10,
        offspring_size=10,
        property_provider=oracle,
    )
    port.advance_ga(3)
    before = set(port.buffer.mol_buffer)
    assert len(before) > len(
        port.get_population()
    ), "history must exceed the population"

    port.update_scoring_config(ConfigPatch(weights={"SAScore": 0.9, "Prob_RB": 0.1}))

    revised = {s for s, (live, _) in port.buffer.mol_buffer.items()}
    assert revised == before, "every molecule ever evaluated must survive the rescore"
    assert port.buffer.unique_evals == len(before), "a rescore must cost no budget"


def test_the_agent_is_never_told_the_stopping_criterion(oracle):
    from agentic_ga.agent.supervisor import TASK_BRIEF
    from agentic_ga.agent.schemas import TOOLS

    forbidden = (
        "patience",
        "out_of_patience",
        "novelty_patience",
        "barren",
        "stale_generation",
    )

    lowered = TASK_BRIEF.lower()
    for word in forbidden:
        assert word not in lowered, f"the brief leaks the stopping criterion: {word!r}"

    tool_text = json.dumps(TOOLS).lower()
    for word in forbidden:
        assert (
            word not in tool_text
        ), f"a tool description leaks the stopping criterion: {word!r}"

    port = InProcessGA(
        starting_smiles=["Oc1ccccc1", "CCc1ccc(O)cc1"], seed=1, property_provider=oracle
    )
    port.advance_ga(1)
    rendered = (
        DigestBuilder()
        .build(port.get_population(), port.get_state(), port.get_scoring_config())
        .render()
        .lower()
    )
    for word in forbidden:
        assert (
            word not in rendered
        ), f"the digest leaks the stopping criterion: {word!r}"


def test_pmo_patience_uses_the_1e_3_threshold_not_an_epsilon():
    from agentic_ga.agent.budget import PATIENCE_THRESHOLD

    assert PATIENCE_THRESHOLD == 1e-3

    scores = {}
    buffer = OracleBuffer(
        lambda s: [scores.get(x, 0.5) for x in s],
        max_unique_evals=10_000,
        freq_log=100,
        patience=3,
    )
    buffer([f"C{'C' * i}O" for i in range(150)])
    buffer.note_generation()

    for smiles in list(buffer.mol_buffer)[:150]:
        buffer.set_live({smiles: 0.5 + 1e-5})
    buffer.set_reference({s: 0.5 + 1e-5 for s in list(buffer.mol_buffer)[:150]})
    for _ in range(3):
        buffer.note_generation()
    assert buffer.out_of_patience, "sub-threshold improvement must not reset patience"


def test_novelty_patience_stops_a_ga_that_only_regenerates_known_molecules():
    buffer = OracleBuffer(
        lambda s: [0.5] * len(s),
        max_unique_evals=10_000,
        freq_log=100,
        novelty_patience=3,
    )
    buffer([f"C{'C' * i}O" for i in range(50)])
    buffer.note_generation()
    assert not buffer.out_of_novelty

    for _ in range(3):
        buffer([f"C{'C' * i}O" for i in range(50)])
        buffer.note_generation()
    assert buffer.out_of_novelty
    assert buffer.unique_evals == 50, "duplicates must not count against the budget"


def test_novelty_patience_resets_when_a_generation_produces_something():
    buffer = OracleBuffer(
        lambda s: [0.5] * len(s),
        max_unique_evals=10_000,
        freq_log=100,
        novelty_patience=3,
    )
    buffer(["CCO"])
    for _ in range(2):
        buffer.note_generation()
    assert not buffer.out_of_novelty

    buffer(["CCCO"])
    buffer.note_generation()
    assert (
        buffer._barren_generations == 0
    ), "a productive generation must reset the counter"


def test_a_run_cannot_proceed_without_ever_stopping():
    buffer = OracleBuffer(
        lambda s: [0.5] * len(s),
        max_unique_evals=40,
        freq_log=10,
        patience=None,
        novelty_patience=3,
    )
    generations = 0
    while not (buffer.exhausted or buffer.out_of_novelty) and generations < 10_000:
        buffer([f"C{'C' * (generations % 4)}O"])
        buffer.note_generation()
        generations += 1
    assert buffer.out_of_novelty, "a GA cycling known molecules must stop on novelty"
    assert generations < 20, f"it took {generations} generations to notice"


def _nitro_pattern():
    from rdkit import Chem

    return [Chem.MolFromSmarts("[$([NX3](=O)=O),$([NX3+](=O)[O-])]")]


def test_rejection_is_memoised_but_still_counts_the_avoided_work():
    buffer = OracleBuffer(
        lambda s: [1.0] * len(s),
        max_unique_evals=10,
        patience=None,
        reject_patterns=_nitro_pattern(),
    )
    for _ in range(3):
        buffer(["O=[N+]([O-])c1ccccc1"])
    assert buffer.unique_evals == 0
    assert buffer.n_rejected_unique == 1, "one distinct molecule"
    assert (
        buffer.n_rejected_calls == 3
    ), "re-proposed every generation; that is work avoided"


def test_without_reject_patterns_the_buffer_is_unchanged():
    calls_a, calls_b = [], []
    batch = ["Oc1ccccc1", "O=[N+]([O-])c1ccccc1", "CCO"]

    plain = OracleBuffer(
        lambda s: (calls_a.append(list(s)) or [1.0] * len(s)),
        max_unique_evals=10,
        patience=None,
    )
    explicit = OracleBuffer(
        lambda s: (calls_b.append(list(s)) or [1.0] * len(s)),
        max_unique_evals=10,
        patience=None,
        reject_patterns=[],
    )

    assert plain(batch) == explicit(batch)
    assert calls_a == calls_b
    assert plain.unique_evals == explicit.unique_evals == 3, "nothing filtered"
    assert plain.metrics()["rejected_unique"] == 0.0
