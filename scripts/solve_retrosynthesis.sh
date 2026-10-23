#!/usr/bin/env bash
# Extend the AiZynthFinder cache for reportable top-100 candidates.
# The shipped cache covers all archived results.
# Usage:
#   pip install aizynthfinder
#   download_public_data aizynth-data/
#   AIZYNTH_CONFIG=aizynth-data/config.yml scripts/solve_retrosynthesis.sh
# Set a distinct AIZYNTH_CONFIG_KEY for a different expansion policy or stock.
set -euo pipefail

: "${AIZYNTH_CONFIG:?set AIZYNTH_CONFIG to your AiZynthFinder config.yml}"
LIMIT=${LIMIT:-0}

python -m agentic_ga.eval.synthesis --collect
python -m agentic_ga.eval.synthesis --solve ${LIMIT:+--limit "$LIMIT"}
python -m agentic_ga.eval.synthesis --report
