import json
import pathlib

import pytest


from agentic_ga.eval import objective_history as oh
from agentic_ga import paths

ARTIFACTS = paths.ARTIFACTS


REVISING = ARTIFACTS / "E4" / "seed01"
FROZEN = ARTIFACTS / "E0" / "seed01"

needs_artifacts = pytest.mark.skipif(
    not (REVISING / "results.json").exists() or not (FROZEN / "results.json").exists(),
    reason="scored artifacts not present in this checkout",
)


@needs_artifacts
def test_the_replay_reproduces_the_scores_the_campaign_wrote():
    for run_dir in (REVISING, FROZEN):
        checked, mismatches = oh.replays_exactly(run_dir)
        assert checked > 100, f"{run_dir} had almost nothing to check"
        assert (
            mismatches == 0
        ), f"{run_dir}: {mismatches}/{checked} molecules did not replay"


@needs_artifacts
def test_the_objective_in_force_moves_with_the_budget():
    entries = oh.history(REVISING)
    last_change = entries[-1][0]
    assert last_change > 0

    early = oh.config_at(REVISING, 0)
    late = oh.config_at(REVISING, last_change)
    assert early != late, "the config at evaluation 0 must not be the config at the end"

    assert oh.config_at(REVISING, last_change - 1) != late


@needs_artifacts
def test_a_prefix_is_scored_only_on_molecules_the_prefix_contains():
    scores = oh.live_scores_at(REVISING, 500)
    molecules = {
        m["smiles"]
        for m in oh.load_molecules(REVISING)
        if int(m.get("index", 0)) <= 500
    }
    assert set(scores) <= molecules
    assert len(scores) > 100


def test_apply_patch_replaces_substructure_lists_and_merges_weights():
    config = {
        "manual_scoring_components": [
            {"prop": "BDE", "weight": 1.0},
            {"prop": "IP", "weight": 1.0},
        ],
        "unwanted_substructures": [{"pattern": "[#8]-[#8]", "weight": "-50%"}],
    }

    patched = oh.apply_patch(
        config,
        {
            "unwanted": [
                {"pattern": "[#8]-[#8]", "weight": "-50%"},
                {"pattern": "[#8]-[#7]", "weight": "-50%"},
            ]
        },
    )
    assert len(patched["unwanted_substructures"]) == 2, "replaced, not appended"

    reweighted = oh.apply_patch(config, {"weights": {"BDE": 2.5}})
    weights = {c["prop"]: c["weight"] for c in reweighted["manual_scoring_components"]}
    assert weights == {"BDE": 2.5, "IP": 1.0}, "named component only, others untouched"

    assert oh.apply_patch(config, {}) == config
    assert config["unwanted_substructures"] == [
        {"pattern": "[#8]-[#8]", "weight": "-50%"}
    ]
