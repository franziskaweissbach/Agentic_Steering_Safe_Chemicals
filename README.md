# Agentic steering of evolutionary search for safe-and-sustainable-by-design chemicals

Code and archived results for the paper submitted to the ML4Molecules: Agentic Systems for Molecular Sciences workshop at NeurIPS 2026.

The archived outputs reproduce Tables 2 and 8 and Figures 2 and 4 without a GPU, API key, or retrosynthesis planner.

## Install

```bash
pip install -e .              # analysis and non-LLM experiments
pip install -e '.[dev]'       # test suite
pip install -e '.[llm]'       # LLM-backed experiments
```

## Reproduce the paper artifacts

```bash
pytest -q                                                   # no external network

python -m agentic_ga.eval.score_runs                        # per-run evaluation
python -m agentic_ga.eval.overview --flat                   # aggregate diagnostic summary

python analysis/table_results.py                            # Tables 2 and 8, as LaTeX
python analysis/figure_criterion_mechanism.py               # Figure 2
python analysis/figure_evaluation_auc.py                    # Figure 4
```

The analysis scripts read `artifacts/evaluation.json`, a snapshot of the scoring pass. Regenerate it with
`python -m agentic_ga.eval.score_runs --json artifacts/evaluation.json`. The archived records also
support exact replay of every objective revision with `python -m agentic_ga.eval.objective_history --check`.


## Run the search

```bash
python -m agentic_ga.experiments.run --experiment E4 --seed 1 --dry-run --evals 1200
```

`--dry-run` uses deterministic worker and supervisor implementations and requires no
model endpoints. It exercises every code path except the model calls.

For model-backed runs, E3-E9 require a worker endpoint; E4-E7 also require a supervisor endpoint:

```bash
source scripts/serve_worker.sh                    # vLLM, llama-3.3-70b, with tool calling
export SUPERVISOR_BASE_URL=<url> SUPERVISOR_API_KEY=<key>
python -m agentic_ga.experiments.smoke            # one live call per tier
scripts/run_grid.sh                               # 12 experiments x 8 seeds
```

## The experiments

Every experiment except E0 uses diversity-aware survivor selection. All experiments use 120 molecules per
generation, 70 offspring, mutation rate 0.067, a 10,000-evaluation budget, patience 10, and the
same eight starting populations. Patience is evaluated once per generation from the mean live-objective
score of the top 100 molecules; an improvement below 0.001 increments the counter. Reported optimization
AUCs use the frozen reference objective and carry the terminal value to 10,000 evaluations.

| | Purpose | LLM role |
|---|---|---|
| E0 | plain GA, score-elitist selection | — |
| E1 | diversity-aware selection | — |
| E2 | structural alerts as a hard filter | — |
| E3 | batched MOLLEO-style crossover | crossover operator |
| **E4** | the two-tier agent | steering of population and objective |
| E5 | E4 with the objective frozen | steering of population |
| E6 | worker tier only | population pruning |
| E7 | supervisor tier only | steering |
| E8 | E4 with a llama supervisor | steering |
| E9 | one llama tier, called every round | steering |
| E10 | E1 with a fixed poly-hydroxyl penalty | — |
| E11 | E1 with fixed poly-hydroxyl, peroxide and N–O penalties | — |

## Layout

| Path | What it is |
|---|---|
| `agentic_ga/oracle/` | The objective: property predictions, scaling, structural alerts. |
| `agentic_ga/ga/` | The genetic algorithm, the surface the agent acts through, the LLM operators. |
| `agentic_ga/agent/` | The two tiers, the population digest, the eight tools, the triggers. |
| `agentic_ga/experiments/` | E0–E11 and the campaign runner. |
| `agentic_ga/eval/` | The independent evaluation, applied only after a campaign ends. |
| `analysis/` | The figure and table scripts. |
| `artifacts/` | Every reported run, plus the property and retrosynthesis caches. |
| `data/` | The 249 structural alerts and the eight starting populations. |

Each run directory holds `manifest.json` (what was run), `trace.jsonl` (every action, tool call
and model turn), `results.json` (the top-100 and the metrics) and `molecules.jsonl` (every
molecule ever evaluated, with scores, its properties and its origin).

## The property oracle

Molecular properties are obtained from a remote oracle configured with `ORACLE_URL`. For offline
reproduction, `artifacts/property_cache.sqlite` contains the oracle outputs for all 62,640 molecules
evaluated in the reported runs.

Property lookup proceeds as:

    frozen cache -> ORACLE_URL, if configured -> raise


`artifacts/synthesis_cache.sqlite` does the same for AiZynthFinder: 23,952 verdicts under the
default USPTO expansion policy and ZINC stock. `scripts/solve_retrosynthesis.sh` extends it.