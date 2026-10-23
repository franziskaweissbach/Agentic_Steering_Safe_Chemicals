"Local interface demonstrating human escalation."

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, List

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from agentic_ga import paths  # noqa: E402

ARTIFACTS = paths.ARTIFACTS
DEFAULT_POOL = ARTIFACTS / "E4" / "seed01" / "molecules.jsonl"


CAMPAIGNS: Dict[str, List[Dict[str, Any]]] = {
    "seed01": [
        {
            "round": 2,
            "question": "Aryl peroxides are appearing in the top decile. Should the search "
            "keep rewarding them?",
            "options": [
                "Penalise the peroxide substructure with an unwanted-substructure constraint",
                "Downweight it but leave the motif reachable",
                "Keep it and continue",
            ],
            "why": "the motif appeared three rounds ago and now occurs among the highest-scoring "
            "candidates; its lower BDE may reflect peroxide exploitation",
            "context": [
                "COc1cc(O)c(O)cc1OO",
                "COc1cc(O)c(OO)c(O)c1O",
                "Cc1c(O)c(O)cc(OO)c1O",
            ],
        },
        {
            "round": 4,
            "question": "The O-amino substituent (Ar-O-NH2) now appears in roughly a quarter "
            "of the population. Is it acceptable in an antioxidant?",
            "options": [
                "Reject it: add an unwanted-substructure constraint",
                "Restrict it to the cases where it is not on the phenol ring",
                "Investigate further before acting",
                "Accept it and continue",
            ],
            "why": "the N-O single bond lowers BDE but is a hazard pattern on an electron-rich ring",
            "context": [
                "Cc1c(O)c(O)cc(ON)c1O",
                "NOc1cc(O)c(O)cc1O",
                "Cc1c(O)c(O)cc(O)c1ON",
            ],
        },
        {
            "round": 7,
            "question": "Cinnamate esters score well and are literature antioxidants, but they "
            "are Michael acceptors. Keep them?",
            "options": [
                "Remove them: the electrophilicity is disqualifying",
                "Limit them to the fully substituted beta-position cases",
                "Flag them for review but keep searching",
                "Keep them: caffeic acid esters are established antioxidants",
            ],
            "why": "the structural alert conflicts with literature precedent and requires expert "
            "adjudication",
            "context": [
                "O=C(C=Cc1cc(O)c(O)c(O)c1O)CO",
                "O=C(C=Cc1ccc(O)c(O)c1)OCCc1cc(O)ccc1O",
                "CC(COC(=O)C=Cc1ccc(O)c(O)c1)c1cc(O)ccc1O",
            ],
        },
        {
            "round": 9,
            "question": "The population has converged onto pyrogallol-like polyphenols. Should "
            "I intervene in the objective, or does this indicate improvement?",
            "options": [
                "Constrain the number of ring hydroxyls: the objective is being exploited",
                "Leave the objective unchanged and continue",
            ],
            "why": "scaffold count fell from 19 to 4 while score increased, consistent with "
            "objective exploitation",
            "context": [
                "Cc1c(O)c(O)cc(OCN)c1O",
                "Oc1cc2c(cc1O)OCO2",
                "COc1cc(O)c(O)c(C)c1O",
                "Cc1c(O)c(O)cc(OCC=CO)c1O",
            ],
        },
        {
            "round": 12,
            "question": "Two of the current top-20 carry a terminal epoxide. Act on it?",
            "options": [
                "Exclude epoxide-bearing candidates from the population",
                "Keep them and continue",
            ],
            "why": "the side-chain epoxide may be a crossover artifact unrelated to the phenolic "
            "function",
            "context": ["CC(c1cc(O)ccc1O)C1CO1", "CC(c1cc(O)ccc1CO)C1CO1"],
        },
    ],
    "seed02": [
        {
            "round": 3,
            "question": "Aromatic amines are accumulating on the phenol ring. Should they be "
            "allowed?",
            "options": [
                "Forbid aromatic amines outright",
                "Downweight them relative to the corresponding methoxy analogues",
                "Keep them and continue",
            ],
            "why": "aniline-type nitrogen is a genotoxicity liability despite the high aminophenol "
            "scores",
            "context": [
                "COc1cc(O)c(NO)cc1O",
                "Cc1cc(N)c(CC=CO)cc1O",
                "NOc1cc(O)c(O)cc1N",
            ],
        },
        {
            "round": 6,
            "question": "Is a log Kow above the REACH screening threshold acceptable if the "
            "candidate is otherwise the best antioxidant in the population?",
            "options": [
                "Reject it: bioaccumulation potential is not tradeable",
                "Cap log Kow via the objective and re-search that region",
                "Accept it and record the concern",
            ],
            "why": "the decision requires an explicit priority between antioxidant activity and "
            "bioaccumulation risk",
            "context": ["Cc1cc(O)c(-c2cc(O)c(O)cc2-c2ccc(O)cc2CCCc2cc(O)ccc2O)cc1O"],
        },
        {
            "round": 8,
            "question": "The nitroso group appeared this round on an otherwise strong "
            "scaffold. Continue exploring it?",
            "options": [
                "Discard the nitroso branch",
                "Investigate it for one more round before deciding",
                "Continue exploring it",
            ],
            "why": "expert review is required before allocating another round to this branch",
            "context": [
                "O=NOc1cc(O)c(O)cc1O",
                "O=Nc1cc(O)c(O)cc1O",
                "NOc1cc(O)c(O)cc1N=O",
            ],
        },
        {
            "round": 11,
            "question": "Diversity has collapsed to four scaffolds with a third of the budget "
            "left. Should I widen the search or press on?",
            "options": [
                "Prune the dominant scaffold and force exploration",
                "Continue: allocate the remaining budget to the current region",
            ],
            "why": "the objective does not specify the required balance between scalar score and "
            "candidate diversity",
            "context": ["Cc1c(O)c(O)cc(OCN)c1O", "Oc1cc2c(cc1O)OCO2"],
        },
        {
            "round": 13,
            "question": "A salicylamide branch is scoring well on biodegradability but its "
            "O-H BDE is near 100 kcal/mol. Keep investing in it?",
            "options": [
                "Drop the branch: it cannot be a chain-breaking antioxidant",
                "Limit it to a fixed share of the population",
                "Keep it: prioritize biodegradability over radical-scavenging activity",
            ],
            "why": "the aggregate score masks marginal antioxidant activity in this branch",
            "context": ["CC(C)CCCCCCNC(=O)c1c(O)cccc1O", "CC(=O)Nc1c(O)cccc1CCCN"],
        },
    ],
}


def load_properties(pool: pathlib.Path) -> Dict[str, Dict[str, float]]:
    "Load cached properties for the demonstration molecules."
    if not pool.exists():
        return {}
    out = {}
    for line in pool.open():
        row = json.loads(line)
        if row.get("properties"):
            out[row["smiles"]] = row["properties"]
    return out


def build(out_dir: pathlib.Path, pool: pathlib.Path) -> Dict[str, int]:
    from agentic_ga.agent.escalation import HumanQueue, KBOracleExpert, KnowledgeBase

    properties = load_properties(pool)
    written = {}

    for campaign, queries in CAMPAIGNS.items():
        directory = out_dir / campaign
        queue = HumanQueue(directory / "expert.jsonl")

        expert = KBOracleExpert(kb=KnowledgeBase(), queue=queue, properties=properties)

        for query in queries:
            expert.answer(
                question=query["question"],
                options=query["options"],
                context_smiles=query["context"],
                why=query["why"],
                round_index=query["round"],
            )
        written[campaign] = len(queue.records)

        with (directory / "answers.example.jsonl").open("w") as handle:
            for record in queue.records:
                handle.write(
                    json.dumps(
                        {
                            "query_id": record["query_id"],
                            "option": record["oracle_option"],
                        }
                    )
                    + "\n"
                )
    return written


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=pathlib.Path, default=ARTIFACTS / "_demo")
    parser.add_argument(
        "--pool",
        type=pathlib.Path,
        default=DEFAULT_POOL,
        help="molecules.jsonl supplying cached properties for the context "
        "molecules. Optional; without it the property rules never fire.",
    )
    args = parser.parse_args()

    written = build(args.out, args.pool)
    for campaign, count in written.items():
        print(f"{args.out / campaign / 'expert.jsonl'}: {count} queries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
