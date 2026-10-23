import pytest

from agentic_ga.agent.loop import (
    CampaignConfig,
    TriggerState,
    evaluate_triggers,
    run_campaign,
)
from agentic_ga.eval.score_runs import bootstrap_ci, paired_contrast
from agentic_ga.experiments import registry as arm_registry
from agentic_ga.agent.supervisor import ScriptedSupervisor
from agentic_ga.agent.worker import RuleBasedWorker


def _run(port, **overrides):
    options = {"arm": "E4", "generations_per_round": 2, "max_rounds": 6, **overrides}
    config = CampaignConfig(**options)
    script = [[{"tool": "note", "input": {"assessment": "a"}}]] * (
        options["max_rounds"] + 1
    )
    return run_campaign(
        port,
        config,
        seed=7,
        worker=RuleBasedWorker(),
        supervisor=ScriptedSupervisor(script),
    )


def test_a_campaign_runs_end_to_end(port_factory):
    result = _run(port_factory())
    assert result.rounds
    assert result.worker_calls == len(result.rounds)
    assert result.supervisor_calls >= 1, "round 0 always triggers"
    assert result.stopped_reason


def test_the_loop_stops_when_the_budget_is_spent(port_factory):
    result = _run(port_factory(max_unique_evals=150), max_rounds=40)
    assert result.stopped_reason == "budget_exhausted"


def test_the_agent_can_stop_the_campaign(port_factory):
    config = CampaignConfig(arm="E4", generations_per_round=1, max_rounds=6)
    script = [[{"tool": "stop_campaign", "input": {"reason": "converged"}}]]
    result = run_campaign(
        port_factory(),
        config,
        seed=7,
        worker=RuleBasedWorker(),
        supervisor=ScriptedSupervisor(script),
    )
    assert result.stopped_reason.startswith("agent_stop")
    assert len(result.rounds) == 1


def test_the_supervisor_call_cap_is_enforced_and_suppression_is_counted(port_factory):
    result = _run(
        port_factory(), max_rounds=6, max_supervisor_calls=2, periodic_rounds=1
    )
    assert result.supervisor_calls == 2
    assert result.supervisor_suppressed >= 1, "a suppressed trigger is itself a result"


def test_the_worker_only_arm_applies_its_own_drops(port_factory):
    config = CampaignConfig(
        arm="E6",
        generations_per_round=2,
        max_rounds=4,
        use_supervisor=False,
        apply_worker_actions=True,
    )
    result = run_campaign(port_factory(), config, seed=7, worker=RuleBasedWorker())
    assert result.supervisor_calls == 0
    assert result.worker_calls == len(result.rounds)


def test_the_supervisor_only_arm_runs_without_a_worker(port_factory):
    config = CampaignConfig(
        arm="E7", generations_per_round=2, max_rounds=3, use_worker=False
    )
    result = run_campaign(
        port_factory(), config, seed=7, supervisor=ScriptedSupervisor([[]] * 3)
    )
    assert result.worker_calls == 0
    assert result.supervisor_calls >= 1


def test_the_frozen_objective_arm_cannot_change_the_objective(port_factory):
    port = port_factory()
    config = CampaignConfig(
        arm="E5",
        generations_per_round=2,
        max_rounds=3,
        blocked_tools=("adjust_objective", "add_constraint"),
    )
    script = [
        [
            {
                "tool": "adjust_objective",
                "input": {"weights": {"BDE": 7.0}, "rationale": "r"},
            }
        ]
    ] * 3
    run_campaign(
        port,
        config,
        seed=7,
        worker=RuleBasedWorker(),
        supervisor=ScriptedSupervisor(script),
    )
    weights = {
        c["prop"]: c["weight"]
        for c in port.get_scoring_config()["manual_scoring_components"]
    }
    assert weights["BDE"] == 1.0


def test_every_round_is_recorded_with_the_reportable_fields(port_factory):
    record = _run(port_factory()).rounds[0]
    for field in (
        "triggers",
        "supervisor_called",
        "worker_flag_rate",
        "entropy",
        "unique_scaffolds",
        "evals_used",
        "digest_chars",
    ):
        assert hasattr(record, field)


class _Stats:

    def __init__(
        self,
        entropy,
        best,
        n_clusters=90,
        cluster_entropy=6.2,
        cluster_evenness=0.92,
        largest_cluster_share=0.05,
    ):
        self.entropy = entropy
        self.best = best
        self.n_clusters = n_clusters
        self.cluster_entropy = cluster_entropy
        self.cluster_evenness = cluster_evenness
        self.largest_cluster_share = largest_cluster_share


class _Digest:
    def __init__(
        self,
        entropy=2.0,
        best=0.5,
        history_entropy=None,
        cluster_evenness=0.92,
        largest_cluster_share=0.05,
        cluster_entropy=6.2,
        history_cluster_entropy=None,
    ):
        self.stats = _Stats(
            entropy,
            best,
            cluster_entropy=cluster_entropy,
            cluster_evenness=cluster_evenness,
            largest_cluster_share=largest_cluster_share,
        )
        history = history_cluster_entropy or [cluster_entropy]
        self.history = [
            _Stats(
                e,
                best,
                cluster_entropy=hc,
                cluster_evenness=cluster_evenness,
                largest_cluster_share=largest_cluster_share,
            )
            for e, hc in zip(history_entropy or [entropy] * len(history), history)
        ]


class _Report:
    def __init__(self, flag_rate):
        self._rate = flag_rate

    @property
    def flag_rate(self):
        return self._rate

    def motifs(self):
        return []


def _fire(
    round_index, digest, report=None, state=None, trigger_state=None, **config_kwargs
):
    return evaluate_triggers(
        round_index,
        digest,
        report,
        state or {"unique_evals": 0, "max_unique_evals": 1000},
        trigger_state or TriggerState(),
        CampaignConfig(**config_kwargs),
    )


def test_round_zero_always_triggers():
    assert "first_round" in _fire(0, _Digest())


def test_the_periodic_trigger_fires_every_third_round():
    assert "periodic" in _fire(3, _Digest())
    assert "periodic" not in _fire(4, _Digest())


def test_a_high_worker_flag_rate_triggers():
    assert any("worker_flag_rate" in t for t in _fire(1, _Digest(), _Report(0.5)))
    assert not any("worker_flag_rate" in t for t in _fire(1, _Digest(), _Report(0.1)))

    assert any("worker_flag_rate" in t for t in _fire(1, _Digest(), _Report(0.25)))
    assert not any("worker_flag_rate" in t for t in _fire(1, _Digest(), _Report(0.20)))


def test_a_normal_phenol_population_does_not_trigger_a_collapse():
    healthy = _Digest(
        entropy=0.07,
        cluster_entropy=6.36,
        cluster_evenness=0.92,
        largest_cluster_share=0.05,
    )
    assert not any("scaffold_collapse" in t for t in _fire(1, healthy))


def test_the_retired_murcko_floor_is_off_by_default():
    assert CampaignConfig().entropy_floor is None
    assert CampaignConfig().entropy_drop is None
    on = _fire(1, _Digest(entropy=0.07), entropy_floor=1.0)
    assert any("murckoH" in t for t in on)


def test_a_collapse_fires_below_the_cluster_evenness_floor():
    collapsed = _Digest(cluster_evenness=0.30, cluster_entropy=1.2)
    assert any("scaffold_collapse(J=" in t for t in _fire(1, collapsed))


def test_a_collapse_fires_when_one_cluster_takes_over():
    dominated = _Digest(cluster_evenness=0.95, largest_cluster_share=0.80)
    assert any("top=" in t for t in _fire(1, dominated))


def test_a_collapse_fires_on_a_sharp_cluster_entropy_drop():
    falling = _Digest(cluster_entropy=4.0, history_cluster_entropy=[6.5, 4.0])
    assert any("dHc=" in t for t in _fire(1, falling))


def test_the_reason_string_says_which_condition_fired():
    fired = _fire(1, _Digest(cluster_evenness=0.20, largest_cluster_share=0.90))
    reason = next(t for t in fired if "scaffold_collapse" in t)
    assert "J=" in reason and "top=" in reason


def test_stagnation_triggers_after_a_flat_run():
    state = TriggerState()
    fired = []
    for round_index in range(1, 6):
        fired = _fire(round_index, _Digest(best=0.5), trigger_state=state)
    assert any("stagnation" in t for t in fired)


def test_a_budget_checkpoint_fires_once_only():
    state = TriggerState()
    first = _fire(
        1,
        _Digest(),
        state={"unique_evals": 300, "max_unique_evals": 1000},
        trigger_state=state,
    )
    second = _fire(
        2,
        _Digest(),
        state={"unique_evals": 400, "max_unique_evals": 1000},
        trigger_state=state,
    )
    assert any("budget_checkpoint(25%)" in t for t in first)
    assert not any("budget_checkpoint(25%)" in t for t in second)


def test_a_quiet_round_fires_nothing():
    assert (
        _fire(
            2, _Digest(entropy=2.0, best=0.5, history_entropy=[2.0, 2.0]), _Report(0.05)
        )
        == []
    )


def test_recurring_motifs_need_repetition_across_rounds():
    from agentic_ga.agent.schemas import RECURRING_MOTIF_ROUNDS

    state = TriggerState()
    for _ in range(RECURRING_MOTIF_ROUNDS - 1):
        assert state.observe_motifs(["gem-diol"]) == []
    assert state.observe_motifs(["gem-diol"]) == ["gem-diol"]


def test_every_experiment_shares_the_same_evaluation_budget():
    assert len({a.max_unique_evals for a in arm_registry.EXPERIMENTS.values()}) == 1


def test_static_controls_differ_from_e1_only_by_valid_penalties():
    from rdkit import Chem

    e1 = arm_registry.get("E1")
    for name in arm_registry.STATIC_CONTROLS:
        exp = arm_registry.get(name)
        assert exp.static_unwanted
        for entry in exp.static_unwanted:
            assert Chem.MolFromSmarts(entry["pattern"]) is not None
        assert not exp.is_agent_experiment
        assert exp.diverse_selection == e1.diverse_selection
        assert exp.patience == e1.patience


def test_bootstrap_ci_brackets_the_mean_and_is_reproducible():
    differences = [1.0, 2.0, 3.0, 2.0, 1.0, 4.0]
    low, high = bootstrap_ci(differences)
    assert low < sum(differences) / len(differences) < high
    assert bootstrap_ci(differences) == bootstrap_ci(
        differences
    ), "seeded, so reproducible"


def test_oversight_frequency_is_reported_normalised_by_evaluations(port_factory):
    result = _run(port_factory())
    evals = result.metrics["unique_evals"]
    expected = 1000.0 * result.supervisor_calls / evals
    assert result.metrics["supervisor_calls_per_1k_evals"] == pytest.approx(expected)
    assert "supervisor_calls_per_1k_evals" in result.summary()
