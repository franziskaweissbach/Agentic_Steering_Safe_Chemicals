import json
import pathlib
import subprocess
import sys
import textwrap

import pytest
from rdkit import Chem

from agentic_ga.eval.independent_evaluation import (
    ALERTS_PATH,
    BANDS,
    FROZEN_SPEC,
    IndependentEvaluation,
    diversity_metrics,
    evaluation_spec,
)

REPO = pathlib.Path(__file__).resolve().parents[1]

IDEAL = {"Prob RB": 0.9, "SAScore": 2.0, "BDE": 80.0, "IP": 155.0, "LogKow": 2.0}


def test_the_agent_never_imports_the_evaluation():
    script = textwrap.dedent("""
        import sys
        sys.path.insert(0, %r)

        from agentic_ga.ga.inproc import InProcessGA, default_config
        from agentic_ga.agent.loop import CampaignConfig, run_campaign
        from agentic_ga.agent.supervisor import ScriptedSupervisor
        from agentic_ga.agent.worker import RuleBasedWorker
        from agentic_ga.agent.escalation import KBOracleExpert, KnowledgeBase
        from tests.conftest import START, fake_oracle

        port = InProcessGA(START, seed=3, config=default_config(), population_size=30,
                           offspring_size=20, max_unique_evals=400, freq_log=50,
                           patience=None, property_provider=fake_oracle)
        script = [[{"tool": "note", "input": {"assessment": "a"}}],
                  [{"tool": "adjust_objective",
                    "input": {"weights": {"BDE": 3.0}, "rationale": "r"}}],
                  [{"tool": "ask_expert",
                    "input": {"question": "Acceptable?",
                              "options": ["Remove them", "Keep them"], "why": "w"}}]]
        run_campaign(port, CampaignConfig(arm="E4", generations_per_round=2, max_rounds=4),
                     seed=3, worker=RuleBasedWorker(),
                     supervisor=ScriptedSupervisor(script),
                     expert=KBOracleExpert(kb=KnowledgeBase()))

        leaked = sorted(m for m in sys.modules if m.startswith("agentic_ga.eval"))
        print("LEAKED:" + ",".join(leaked))
    """) % (str(REPO),)

    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, cwd=str(REPO)
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    leaked = [line for line in proc.stdout.splitlines() if line.startswith("LEAKED:")][
        0
    ]
    assert leaked == "LEAKED:", f"the campaign imported evaluation code: {leaked}"


def test_the_runner_does_not_import_the_evaluation_at_module_level():
    import ast

    source = (REPO / "agentic_ga" / "experiments" / "run.py").read_text()
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    offenders = {name for name in imported if name.startswith("agentic_ga.eval")}
    assert not offenders, f"the campaign runner imports evaluation code: {offenders}"


@pytest.fixture(scope="module")
def frozen_alerts():
    return json.loads(ALERTS_PATH.read_text())


def test_bands_are_independent_of_the_frozen_scale_spec():
    assert set(BANDS) == {"Prob RB", "LogKow", "IP", "BDE", "Molecular Weight"}
    assert "SAScore" in FROZEN_SPEC and "SAScore" not in BANDS


def test_band_values_match_the_cited_literature_thresholds():
    assert BANDS["Prob RB"] == (0.75, None)
    assert BANDS["LogKow"] == (None, 3.0)
    assert BANDS["IP"] == (150.0, 180.0)
    assert BANDS["BDE"] == (76.0, 86.0)
    assert BANDS["Molecular Weight"] == (90.0, 500.0)


def test_the_ideal_molecule_passes_every_band():
    verdict = IndependentEvaluation().verdict("Oc1ccccc1", IDEAL)
    assert verdict.bands_pass, verdict.passes


def test_a_missing_property_fails_its_band_rather_than_being_skipped():
    verdict = IndependentEvaluation().verdict(
        "Oc1ccccc1", {k: v for k, v in IDEAL.items() if k != "BDE"}
    )
    assert not verdict.passes["BDE"]
    assert not verdict.bands_pass


def test_the_criterion_is_conjunctive_so_reweighting_cannot_reach_it():
    evaluation = IndependentEvaluation()
    values = dict(IDEAL, **{"Prob RB": 0.0})
    verdict = evaluation.verdict("Oc1ccccc1", values)
    assert not verdict.suitable
    assert sum(verdict.passes.values()) >= 4, "only the one band fails"


def test_a_structural_alert_disqualifies_a_band_passing_molecule():
    verdict = IndependentEvaluation().verdict("Nc1ccc(O)cc1", IDEAL)
    assert verdict.bands_pass
    assert verdict.n_alerts > 0
    assert not verdict.suitable


def test_graded_companions_are_reported_alongside_the_hard_threshold():
    evaluation = IndependentEvaluation()
    molecules = ["Oc1ccccc1", "Nc1ccc(O)cc1"]
    scored = evaluation.score_run(
        [(s, 0.9) for s in molecules], {s: IDEAL for s in molecules}
    )
    for key in (
        "mean_alerts",
        "alert_free_fraction",
        "bands_pass_fraction",
        "per_band_pass_fraction",
        "diversity_top100",
    ):
        assert key in scored
    assert scored["alert_free_fraction"] == pytest.approx(0.5)


def test_the_evaluation_spec_hashes_stably():
    from agentic_ga.agent.trace import content_hash

    assert content_hash(evaluation_spec()) == content_hash(evaluation_spec())


def test_diversity_metrics_on_identical_molecules_is_zero():
    metrics = diversity_metrics(["Oc1ccccc1"] * 5)
    assert metrics["diversity_top100"] == pytest.approx(0.0)
    assert metrics["int_div1"] == pytest.approx(0.0)
    assert metrics["n_molecules"] == 5
    assert (
        metrics["int_div1"] == metrics["diversity_top100"]
    ), "IntDiv1 is the same quantity"


def test_every_frozen_alert_parses_in_rdkit(frozen_alerts):
    for alert in frozen_alerts["alerts"]:
        assert Chem.MolFromSmarts(alert["pattern"]) is not None, alert["name"]


def test_the_reference_hit_rate_is_reported_and_not_gated(frozen_alerts):
    curation = frozen_alerts["curation"]
    assert curation["hit_rate_is_a_gate"] is False
    ceiling = curation["max_hit_rate"]
    over = [a["name"] for a in frozen_alerts["alerts"] if a["hit_rate"] > ceiling]
    assert curation["n_over_reference_ceiling"] == len(over)

    for alert in frozen_alerts["alerts"]:
        if alert["hit_rate"] <= ceiling:
            assert "over_reference_ceiling" not in alert, alert["name"]


def test_every_endpoint_is_represented(frozen_alerts):
    kept = frozen_alerts["curation"]["kept_by_endpoint"]
    assert kept.get("aquatic_toxicity", 0) >= 10
    assert kept.get("genotoxicity", 0) >= 10
    assert kept.get("glaxo_reactive", 0) >= 10
    assert kept.get("un_bretherick", 0) >= 10


def test_the_toxicity_endpoints_are_whole_toxalerts_publications(frozen_alerts):
    from agentic_ga.agent.trace import content_hash

    alerts = frozen_alerts["alerts"]
    toxicity = [
        a for a in alerts if a["endpoint"] in ("aquatic_toxicity", "genotoxicity")
    ]
    assert len(toxicity) == 188
    assert content_hash(toxicity) == "cf41a5a876b55187"

    assert all(a.get("alert_id", "").startswith("TA") for a in toxicity)
    assert all("alert_id" not in a for a in alerts if a not in toxicity)


def test_no_verhaar_alert_survives_and_aquatic_is_hermens_entire(frozen_alerts):
    aquatic = [
        a for a in frozen_alerts["alerts"] if a["endpoint"] == "aquatic_toxicity"
    ]
    assert len(aquatic) == 49
    assert {a["source"] for a in aquatic} == {"HERMENS_1990"}
    assert all(a["publication"] == "1990 Hermens" for a in aquatic)


def test_the_endpoint_swap_left_the_glaxo_block_alone(frozen_alerts):
    from agentic_ga.agent.trace import content_hash

    glaxo = [a for a in frozen_alerts["alerts"] if a["endpoint"] == "glaxo_reactive"]
    assert len(glaxo) == 31
    assert content_hash(glaxo) == "370e2366db1c7f74"


A6_1_ROWS = {
    "C-C unsaturation": ["acetylenes", "acetylides", "1,2-dienes"],
    "C-Metal, N-Metal": ["Grignard reagents", "organo-lithium compounds"],
    "contiguous nitrogen atoms": [
        "azides",
        "aliphatic azo compounds",
        "diazonium salts",
        "hydrazines",
        "sulphonylhydrazides",
    ],
    "contiguous oxygen atoms": ["peroxides", "ozonides"],
    "N-O": [
        "hydroxylamines",
        "nitrates",
        "nitro compounds",
        "nitroso compounds",
        "N-oxides",
        "1,2-oxazoles",
    ],
    "N-halogen": ["chloramines", "fluoroamines"],
    "O-halogen": ["chlorates", "perchlorates", "iodosyl compounds"],
}


def test_every_row_and_example_of_un_table_a6_1_is_transcribed(frozen_alerts):
    names = {
        a["name"] for a in frozen_alerts["alerts"] if a["endpoint"] == "un_bretherick"
    }

    for row, examples in A6_1_ROWS.items():
        for example in examples:
            assert (
                f"A6.1 {row}: {example}" in names
            ), f"Table A6.1 example not transcribed: {row} / {example}"

    for row in A6_1_ROWS:
        if row == "C-C unsaturation":
            assert (
                f"A6.1 {row}" not in names
            ), "see the block comment: no bare-alkene alert"
        else:
            assert (
                f"A6.1 {row}" in names
            ), f"Table A6.1 row-level feature not transcribed: {row}"


def test_the_un_block_is_pinned(frozen_alerts):
    from agentic_ga.agent.trace import content_hash

    un = [a for a in frozen_alerts["alerts"] if a["endpoint"] == "un_bretherick"]
    assert len(un) == 30
    assert content_hash(un) == "f2bfd0c0fafc14ec"

    assert {a["name"] for a in un if a["source"] == "BRETHERICK"} == {
        "A6.1 C-C unsaturation: ynamines and ynol ethers"
    }


def test_the_explicit_hydrogen_rewrite_is_recorded_and_revives_the_aldehydes(
    frozen_alerts,
):
    rewritten = [a for a in frozen_alerts["alerts"] if "pattern_published" in a]
    assert len(rewritten) == 7
    for alert in rewritten:
        assert alert["pattern"] != alert["pattern_published"]
        assert Chem.MolFromSmarts(alert["pattern"]) is not None

    aldehyde = next(
        a for a in frozen_alerts["alerts"] if a["name"] == "Aldehydes [TA611]"
    )
    propanal = Chem.MolFromSmiles("CCC=O")
    assert not propanal.HasSubstructMatch(
        Chem.MolFromSmarts(aldehyde["pattern_published"])
    ), "the published form is supposed to be the broken one"
    assert propanal.HasSubstructMatch(Chem.MolFromSmarts(aldehyde["pattern"]))


def test_the_dropped_alerts_are_recorded_with_a_reason(frozen_alerts):
    dropped = frozen_alerts["dropped"]
    assert len(dropped) == 2
    assert all(d["dropped_because"] for d in dropped)
    boolean = [d for d in dropped if "boolean extension" in d["dropped_because"]]
    assert (
        len(boolean) == 2
    ), "a candidate was dropped for a reason nobody has looked at"
    assert {d["name"] for d in dropped} == {
        "Alkyl halides with only C, H and halogen atom [TA635]",
        "(Poly) Halogenated cycloalkanes [TA377]",
    }


def test_skin_sensitization_is_excluded(frozen_alerts):
    blob = json.dumps(frozen_alerts["alerts"]).lower()
    assert "sensiti" not in blob


def test_every_alert_carries_its_source_publication(frozen_alerts):
    from agentic_ga.oracle.alerts import citations

    CITATIONS = citations()

    for alert in frozen_alerts["alerts"]:
        assert alert["source"] in CITATIONS, alert["name"]


def test_the_alert_set_leaves_room_to_discriminate(frozen_alerts):
    flagged = frozen_alerts["curation"]["reference_flagged_fraction"]
    assert 0.05 < flagged < 0.80, flagged

    assert (
        flagged <= 0.75
    ), f"{flagged:.1%} leaves too little room for suitability to separate arms"


def test_the_frozen_file_records_its_own_hash(frozen_alerts):
    from agentic_ga.agent.trace import content_hash

    assert frozen_alerts["hash"] == content_hash(frozen_alerts["alerts"])


_GOOD = {"Prob RB": 0.9, "SAScore": 2.0, "BDE": 80.0, "IP": 155.0, "LogKow": 2.0}


def test_an_unsearched_molecule_is_never_suitable_and_never_counted_as_unsolvable():
    from agentic_ga.eval.independent_evaluation import IndependentEvaluation

    evaluation = IndependentEvaluation(solved={"Oc1ccccc1": True})
    seen = evaluation.verdict("Oc1ccccc1", _GOOD)
    unseen = evaluation.verdict("Oc1ccc(O)cc1", _GOOD)

    assert seen.solved is True and seen.suitable
    assert unseen.solved is None and not unseen.suitable
    assert not unseen.synthesis_known


def test_requiring_synthesis_reports_coverage_and_a_solve_rate_over_searched_molecules_only():
    from agentic_ga.eval.independent_evaluation import IndependentEvaluation

    ranked = [("Oc1ccccc1", 0.9), ("Oc1ccc(O)cc1", 0.8), ("Oc1cccc(O)c1", 0.7)]
    props = {s: _GOOD for s, _ in ranked}
    evaluation = IndependentEvaluation(
        solved={"Oc1ccccc1": True, "Oc1ccc(O)cc1": False}
    )

    out = evaluation.score_run(ranked, props)
    assert out["n_solved"] == 1 and out["n_unsolved"] == 1
    assert out["n_synthesis_unknown"] == 1
    assert out["synthesis_coverage"] == pytest.approx(2 / 3)

    assert out["solve_rate"] == pytest.approx(0.5)


def test_requiring_synthesis_without_a_table_would_fail_everything_so_it_is_refused():
    from agentic_ga.eval.independent_evaluation import IndependentEvaluation

    evaluation = IndependentEvaluation(require_solved=True)
    assert evaluation.require_solved is False
    assert evaluation.verdict("Oc1ccccc1", _GOOD).suitable


def test_clusters_separate_a_monophenol_series_that_scaffolds_collapse():
    from agentic_ga.eval.independent_evaluation import (
        _butina_clusters,
        diversity_metrics,
    )

    series = ["Oc1ccccc1C(C)(C)C", "Oc1ccccc1CCCCCC", "Oc1ccccc1C(=O)OCC"]

    assert _butina_clusters(series, 0.3) > 1


def test_the_evaluation_hash_covers_every_part_of_the_definition():
    from agentic_ga.agent.trace import content_hash
    from agentic_ga.eval.independent_evaluation import evaluation_spec

    spec = evaluation_spec()
    assert spec["requires_synthesis"] is True and spec["cluster_cutoff"] == 0.35
    assert spec["cluster_sensitivity_cutoffs"] == [0.3, 0.4]
    assert content_hash(spec) != "7a810195ac110412"


def test_the_pre_registered_start_populations_were_not_touched():
    from agentic_ga.experiments import start_population

    for seed in range(1, 9):
        record = json.loads(
            start_population.path_for(seed, start_population.DEFAULT_DIR).read_text()
        )
        assert record["size"] == 120
        assert (
            "alerts_file_hash" not in record
        ), "the pre-registered populations must not carry the filter's provenance"
