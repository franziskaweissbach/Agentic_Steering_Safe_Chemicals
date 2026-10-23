import io

import pytest

from agentic_ga.agent.digest import DigestBuilder
from agentic_ga.agent.escalation import HumanQueue, KBOracleExpert
from agentic_ga.agent.escalation import (
    ALERT_LOOKUP,
    JUDGMENT,
    KnowledgeBase,
    option_stances,
)
from agentic_ga.agent.dispatch import Dispatcher
from agentic_ga.agent.schemas import (
    MAX_ESCALATIONS_PER_RUN,
    TOOL_NAMES,
    WEIGHT_CHANGE_FACTOR,
    classify_stakes,
)


@pytest.fixture
def wired(port_factory, tmp_path):
    port = port_factory()
    port.advance_ga(2)
    digest = DigestBuilder().build(
        port.get_population(), port.get_state(), port.get_scoring_config()
    )
    expert = KBOracleExpert(
        kb=KnowledgeBase(), queue=HumanQueue(tmp_path / "expert.jsonl")
    )
    dispatcher = Dispatcher(port, expert=expert)
    dispatcher.start_round(digest)
    return port, digest, dispatcher, expert


def test_every_tool_has_a_handler():
    for name in TOOL_NAMES:
        assert hasattr(Dispatcher, f"_do_{name}"), f"no handler for tool {name}"


def test_require_phenol_is_not_reachable_through_any_tool():
    import json

    from agentic_ga.agent.schemas import TOOLS

    assert "require_phenol" not in json.dumps(TOOLS)


def test_no_tool_exposes_the_evaluation():
    import json

    from agentic_ga.agent.schemas import TOOLS

    blob = json.dumps(TOOLS).lower()
    for forbidden in (
        "independent evaluation",
        "suitability",
        "distinct suitable",
        "property band",
        "butina",
        "murcko",
    ):
        assert (
            forbidden not in blob
        ), f"the tool surface leaks the evaluation: {forbidden!r}"


def test_unknown_tool_is_refused_not_raised(wired):
    _, _, dispatcher, _ = wired
    outcome = dispatcher.dispatch("definitely_not_a_tool", {})
    assert not outcome.ok and "unknown tool" in outcome.result


def test_a_malformed_tool_call_does_not_kill_the_campaign(wired):
    _, _, dispatcher, _ = wired
    outcome = dispatcher.dispatch(
        "request_llm_edit", {"kind": "crossover", "smiles": ["CCO"]}
    )
    assert not outcome.ok


def test_invalid_smarts_is_refused_before_it_reaches_the_scorer(wired):
    port, _, dispatcher, _ = wired
    before = port.get_scoring_config()["unwanted_substructures"]
    outcome = dispatcher.dispatch(
        "add_constraint",
        {
            "pattern": "this is not smarts((",
            "weight": "-20%",
            "unwanted": True,
            "rationale": "x",
        },
    )
    assert not outcome.ok
    assert port.get_scoring_config()["unwanted_substructures"] == before


def test_an_invalid_pattern_comes_back_with_the_parser_s_own_reason(wired):
    _, _, dispatcher, _ = wired
    outcome = dispatcher.dispatch(
        "add_constraint",
        {
            "pattern": "[OH]c1c([OH])c([OH])c([OH])",
            "weight": "-40%",
            "unwanted": True,
            "rationale": "tetrahydroxybenzenes autoxidise",
        },
    )
    assert not outcome.ok
    assert "unclosed ring" in outcome.result
    assert (
        not outcome.refused
    ), "a bad argument is the model's error, not a campaign refusal"


def test_an_empty_pattern_does_not_constrain_the_whole_population(wired):
    port, _, dispatcher, _ = wired
    before = port.get_scoring_config()["unwanted_substructures"]
    outcome = dispatcher.dispatch(
        "add_constraint",
        {"pattern": "  ", "weight": "-50%", "unwanted": True, "rationale": "x"},
    )
    assert not outcome.ok
    assert port.get_scoring_config()["unwanted_substructures"] == before


def test_capturing_the_parse_log_leaves_rdkit_logging_off(wired):
    import sys

    from rdkit import Chem

    _, _, dispatcher, _ = wired
    before = sys.stderr
    dispatcher.dispatch(
        "add_constraint",
        {
            "pattern": "Oc1c(O)c(O)",
            "weight": "-30%",
            "unwanted": True,
            "rationale": "x",
        },
    )
    assert sys.stderr is before, "stderr must be restored"

    captured = io.StringIO()
    stderr, sys.stderr = sys.stderr, captured
    try:
        Chem.MolFromSmiles("Oc1c(O)c(O)")
    finally:
        sys.stderr = stderr
    assert (
        captured.getvalue() == ""
    ), "rdApp logging must be off again after the capture"


def test_blocked_tools_are_refused_with_an_explanation(port_factory):
    port = port_factory()
    dispatcher = Dispatcher(port, blocked_tools=("adjust_objective", "add_constraint"))
    outcome = dispatcher.dispatch(
        "adjust_objective", {"weights": {"BDE": 5.0}, "rationale": "x"}
    )
    assert not outcome.ok and "not available" in outcome.result
    weights = {
        c["prop"]: c["weight"]
        for c in port.get_scoring_config()["manual_scoring_components"]
    }
    assert weights["BDE"] == 1.0, "a blocked tool must not have taken effect"


def test_pruning_the_whole_population_is_refused(wired):
    port, _, dispatcher, _ = wired
    everything = [m.smiles for m in port.get_population()]
    outcome = dispatcher.dispatch(
        "prune_population", {"smiles": everything, "rationale": "everything"}
    )
    assert port.get_population(), "a GA cannot search an empty population"
    assert "refused" in outcome.result


def test_pruning_the_whole_population_still_names_the_real_guard(wired):
    port, _, dispatcher, _ = wired
    everything = [m.smiles for m in port.get_population()]
    outcome = dispatcher.dispatch(
        "prune_population", {"smiles": everything, "rationale": "everything"}
    )
    assert not outcome.ok and port.get_population()
    assert "every molecule in the population" in outcome.result
    assert "prune a subset" in outcome.result


@pytest.mark.parametrize("weights", ['{"BDE": 2.0}', ["BDE", 2.0], 3.0])
def test_a_non_object_weights_argument_is_corrected_rather_than_crashing(
    wired, weights
):
    _, _, dispatcher, _ = wired
    outcome = dispatcher.dispatch(
        "adjust_objective", {"weights": weights, "rationale": "r"}
    )

    assert not outcome.ok
    assert "AttributeError" not in outcome.result and "Traceback" not in outcome.result
    assert "must be an object" in outcome.result


def test_a_non_numeric_weight_is_corrected_rather_than_crashing(wired):
    _, _, dispatcher, _ = wired
    outcome = dispatcher.dispatch(
        "adjust_objective", {"weights": {"BDE": "much higher"}, "rationale": "r"}
    )
    assert not outcome.ok
    assert "must be a number" in outcome.result


def test_a_valid_objective_change_still_applies(wired):
    port, _, dispatcher, _ = wired
    outcome = dispatcher.dispatch(
        "adjust_objective", {"weights": {"BDE": 2.0}, "rationale": "r"}
    )
    assert outcome.ok
    weights = {
        c["prop"]: c["weight"]
        for c in port.get_scoring_config()["manual_scoring_components"]
    }
    assert weights["BDE"] == 2.0


def test_a_one_sided_substructure_constraint_applies_cleanly(wired):
    port, _, dispatcher, _ = wired
    outcome = dispatcher.dispatch(
        "add_constraint",
        {
            "pattern": "[CX4]([OX2H])([OX2H])",
            "weight": "-40%",
            "unwanted": True,
            "rationale": "gem-diols are hydrolytically unstable",
        },
    )
    assert outcome.ok, outcome.result
    assert (
        port.get_population()
    ), "scoring must still work with only unwanted patterns set"


def test_a_large_weight_change_is_high_stakes():
    verdict = classify_stakes(
        "adjust_objective", {"weights": {"BDE": 5.0}}, current_weights={"BDE": 1.0}
    )
    assert verdict and "5.0x" in verdict.reasons[0]


def test_a_small_weight_change_is_not_high_stakes():
    assert not classify_stakes(
        "adjust_objective",
        {"weights": {"BDE": WEIGHT_CHANGE_FACTOR}},
        current_weights={"BDE": 1.0},
    )


def test_zeroing_a_weight_is_high_stakes():
    assert classify_stakes(
        "adjust_objective",
        {"weights": {"Prob RB": 0.0}},
        current_weights={"Prob RB": 1.0},
    )


def test_moving_a_scaling_knee_is_high_stakes():
    assert classify_stakes(
        "adjust_objective",
        {"scale_spec": {"BDE": {"target": 60.0}}},
        current_weights={"BDE": 1.0},
    )


def test_a_broad_prune_is_high_stakes():
    assert classify_stakes(
        "prune_population", {"smiles": ["a"] * 20}, population_size=100, would_prune=20
    )
    assert not classify_stakes(
        "prune_population", {"smiles": ["a"] * 5}, population_size=100, would_prune=5
    )


def test_unescalated_high_stakes_actions_are_counted_not_blocked(wired):
    _, _, dispatcher, _ = wired
    dispatcher.dispatch("adjust_objective", {"weights": {"BDE": 9.0}, "rationale": "x"})
    assert dispatcher.unescalated_high_stakes == 1
    assert dispatcher.calls[-1].ok, "the action still goes through"


def test_escalating_first_clears_the_unescalated_counter(wired):
    _, _, dispatcher, _ = wired
    dispatcher.dispatch(
        "ask_expert",
        {
            "question": "Raise the BDE weight?",
            "options": ["Increase it", "Leave it unchanged"],
            "why": "large change",
        },
    )
    dispatcher.dispatch("adjust_objective", {"weights": {"BDE": 9.0}, "rationale": "x"})
    assert dispatcher.unescalated_high_stakes == 0


def _ask(dispatcher, n=1):
    outcomes = []
    for index in range(n):
        outcomes.append(
            dispatcher.dispatch(
                "ask_expert",
                {
                    "question": f"Question {index}?",
                    "options": ["Remove the molecules", "Keep them and continue"],
                    "why": "needs judgment",
                },
            )
        )
    return outcomes


def test_only_one_escalation_per_round(wired):
    _, _, dispatcher, _ = wired
    outcomes = _ask(dispatcher, 2)
    assert outcomes[0].ok and outcomes[0].escalated
    assert not outcomes[1].ok and "already asked" in outcomes[1].result


def test_the_campaign_escalation_budget_is_enforced(wired):
    port, digest, dispatcher, _ = wired
    for round_index in range(MAX_ESCALATIONS_PER_RUN + 3):
        dispatcher.start_round(digest)
        _ask(dispatcher)
    assert dispatcher.escalations_used == MAX_ESCALATIONS_PER_RUN
    assert "spent" in dispatcher.calls[-1].result


def test_an_open_question_is_refused(wired):
    _, _, dispatcher, _ = wired
    outcome = dispatcher.dispatch(
        "ask_expert",
        {"question": "What should I do?", "options": ["anything"], "why": "unsure"},
    )
    assert not outcome.ok and "2 and 4" in outcome.result


def test_option_stances_are_read_from_the_text():
    stances = option_stances(
        [
            "Remove the molecules",
            "Keep them",
            "Downweight the term",
            "Investigate further",
        ]
    )
    assert stances == ["reject", "accept", "restrict", "investigate"]


def test_a_structural_alert_drives_a_reject_and_is_classified_as_a_lookup():
    expert = KBOracleExpert(kb=KnowledgeBase())
    answer = expert.answer(
        question="These molecules keep appearing. Are they acceptable?",
        options=["Penalise and remove them", "Keep them and continue"],
        context_smiles=["Nc1ccc(O)cc1"],
        why="recurring motif",
    )
    assert answer.option == "Penalise and remove them"
    assert answer.kind == ALERT_LOOKUP
    assert "aromatic amine" in answer.citation


def test_no_alert_and_no_property_problem_gives_accept_classified_as_judgment():
    expert = KBOracleExpert(kb=KnowledgeBase())
    answer = expert.answer(
        question="Is this molecule acceptable?",
        options=["Remove it", "Keep it and continue"],
        context_smiles=["Oc1ccccc1"],
        why="checking",
    )
    assert answer.option == "Keep it and continue"
    assert answer.kind == JUDGMENT


def test_a_property_rule_of_thumb_drives_a_restrict():
    expert = KBOracleExpert(
        kb=KnowledgeBase(), properties={"Oc1ccccc1": {"LogKow": 6.0}}
    )
    answer = expert.answer(
        question="Should the lipophilicity limit be tightened?",
        options=["Tighten the LogKow ceiling", "Leave it unchanged"],
        context_smiles=["Oc1ccccc1"],
        why="drifting lipophilic",
    )
    assert answer.option == "Tighten the LogKow ceiling"
    assert answer.kind == JUDGMENT
    assert "REACH" in " ".join(answer.evidence["notes"])


def test_the_oracle_is_deterministic():
    expert = KBOracleExpert(kb=KnowledgeBase())
    args = dict(
        question="Acceptable?",
        options=["Remove it", "Keep it"],
        context_smiles=["Nc1ccc(O)cc1"],
        why="w",
    )
    assert expert.answer(**args).option == expert.answer(**args).option


def test_unrecognisable_options_are_flagged_in_the_rule_rather_than_hidden():
    expert = KBOracleExpert(kb=KnowledgeBase())
    answer = expert.answer(
        question="Which one?",
        options=["Option A", "Option B"],
        context_smiles=[],
        why="w",
    )
    assert "unparseable_options" in answer.rule


def test_every_answer_carries_a_citation():
    expert = KBOracleExpert(kb=KnowledgeBase())
    answer = expert.answer(
        question="Acceptable?",
        options=["Remove it", "Keep it"],
        context_smiles=["Nc1ccc(O)cc1"],
        why="w",
    )
    assert answer.citation and "Kazius" in answer.citation


def test_the_queue_records_what_the_expert_page_and_the_replay_need(tmp_path):
    queue = HumanQueue(tmp_path / "q.jsonl")
    expert = KBOracleExpert(kb=KnowledgeBase(), queue=queue)
    expert.answer(
        question="Acceptable?",
        options=["Remove it", "Keep it"],
        context_smiles=["Nc1ccc(O)cc1"],
        why="w",
        round_index=3,
    )
    record = queue.records[0]
    for field in (
        "query_id",
        "round",
        "question",
        "options",
        "oracle_option",
        "kind",
        "citation",
        "kb_hash",
    ):
        assert field in record


def test_the_queue_truncates_so_a_rerun_does_not_double_count(tmp_path):
    path = tmp_path / "q.jsonl"
    for _ in range(2):
        expert = KBOracleExpert(kb=KnowledgeBase(), queue=HumanQueue(path))
        expert.answer(
            question="Acceptable?",
            options=["Remove it", "Keep it"],
            context_smiles=[],
            why="w",
        )
    assert len([line for line in path.read_text().splitlines() if line]) == 1


def test_timeout_fallback_takes_the_most_conservative_option():
    from agentic_ga.agent.escalation import TimeoutFallbackExpert

    class Broken:
        def answer(self, **kwargs):
            raise TimeoutError("no answer")

    expert = TimeoutFallbackExpert(Broken())
    answer = expert.answer(
        question="q?", options=["Keep it", "Remove it"], context_smiles=[], why="w"
    )
    assert answer.option == "Remove it"
    assert answer.source == "timeout_fallback"
    assert expert.fallbacks == 1


def test_stakes_classification_survives_wrong_types():
    assert not classify_stakes("adjust_objective", {"weights": "increase Prob RB"})
    assert not classify_stakes("adjust_objective", {"weights": {"BDE": "much higher"}})
    assert not classify_stakes("adjust_objective", {"weights": None})
    assert classify_stakes("adjust_objective", {"scale_spec": "BDE lower"}) is not None
    assert not classify_stakes(
        "prune_population", {"smiles": "Oc1ccccc1"}, population_size=10
    )


def test_a_valid_weight_change_is_still_caught_among_invalid_ones():
    verdict = classify_stakes(
        "adjust_objective",
        {"weights": {"BDE": "lots", "Prob RB": 9.0}},
        current_weights={"BDE": 1.0, "Prob RB": 1.0},
    )
    assert verdict and any("Prob RB" in r for r in verdict.reasons)


@pytest.mark.parametrize(
    "tool,payload",
    [
        ("adjust_objective", {"weights": "increase everything", "rationale": "r"}),
        ("prune_population", {"smiles": "Oc1ccccc1", "rationale": "r"}),
        (
            "add_constraint",
            {"pattern": None, "weight": "-20%", "unwanted": True, "rationale": "r"},
        ),
        (
            "request_llm_edit",
            {"kind": "mutation", "smiles": "not-a-list", "instruction": "i"},
        ),
        (
            "ask_expert",
            {"question": "q?", "options": "Remove it or keep it", "why": "w"},
        ),
    ],
)
def test_no_malformed_tool_call_aborts_the_campaign(wired, tool, payload):
    _, _, dispatcher, _ = wired
    outcome = dispatcher.dispatch(tool, payload)
    assert outcome.tool == tool
    assert isinstance(outcome.result, str) and outcome.result


def test_every_tool_has_a_handler():
    from agentic_ga.agent.schemas import TOOL_NAMES

    for name in TOOL_NAMES:
        assert hasattr(Dispatcher, f"_do_{name}"), f"no handler for tool {name}"


def test_inspect_population_passes_similarity_through(wired):
    _, digest, dispatcher, _ = wired
    target = digest.molecules[0].smiles
    outcome = dispatcher.dispatch(
        "inspect_population",
        {"order_by": "similarity", "similar_to": target, "limit": 3},
    )
    assert outcome.ok
    assert outcome.result.splitlines()[0].endswith("|Sim")


def test_a_non_string_similar_to_is_ignored_rather_than_crashing(wired):
    _, _, dispatcher, _ = wired
    outcome = dispatcher.dispatch(
        "inspect_population", {"order_by": "score", "similar_to": ["Oc1ccccc1"]}
    )
    assert outcome.ok and "|Sim" not in outcome.result.splitlines()[0]
