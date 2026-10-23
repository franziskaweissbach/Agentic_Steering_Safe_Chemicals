"Create and load deterministic starting populations."

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, List, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from agentic_ga.agent.trace import content_hash  # noqa: E402

from agentic_ga import paths  # noqa: E402

DEFAULT_DIR = paths.DATA / "start_populations"
ALERT_FILTERED_DIR = paths.DATA / "start_populations_alert_filtered"


ALERTS_PATH = paths.DATA / "structural_alerts.json"


PHENOL_SMARTS = "[OH]c1ccccc1"


def alert_patterns() -> List[Any]:
    "Compile every SMARTS pattern in the frozen alert set."
    from rdkit import Chem

    frozen = json.loads(ALERTS_PATH.read_text())
    compiled = [(a["name"], Chem.MolFromSmarts(a["pattern"])) for a in frozen["alerts"]]
    missing = [name for name, pattern in compiled if pattern is None]
    if missing:
        raise ValueError(f"frozen alert set has unparseable SMARTS: {missing}")
    return [pattern for _name, pattern in compiled]


def read_pool(path: pathlib.Path) -> List[str]:
    "One SMILES per line, or a parquet/CSV with a `smiles` column."
    if path.suffix == ".parquet":
        import pandas as pd

        return (
            pd.read_parquet(path, columns=["smiles"])["smiles"]
            .dropna()
            .unique()
            .tolist()
        )
    if path.suffix == ".csv":
        import pandas as pd

        return pd.read_csv(path)["smiles"].dropna().unique().tolist()
    return [line.split()[0] for line in path.read_text().splitlines() if line.strip()]


def build(
    seed: int, size: int, pool: Sequence[str], exclude_alerts: bool = False
) -> List[str]:
    "Sample `size` phenol-containing molecules deterministically from `pool`."
    import numpy as np
    from rdkit import Chem

    phenol = Chem.MolFromSmarts(PHENOL_SMARTS)
    pool = list(pool)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pool))
    patterns = alert_patterns() if exclude_alerts else []

    chosen: List[str] = []
    seen = set()
    for index in order:
        mol = Chem.MolFromSmiles(pool[index])
        if mol is None or not mol.HasSubstructMatch(phenol):
            continue
        if any(mol.HasSubstructMatch(p) for p in patterns):
            continue
        canonical = Chem.MolToSmiles(mol, canonical=True)
        if canonical in seen:
            continue
        seen.add(canonical)
        chosen.append(canonical)
        if len(chosen) >= size:
            break
    return sorted(chosen)


def path_for(seed: int, directory: pathlib.Path = DEFAULT_DIR) -> pathlib.Path:
    return directory / f"seed{seed:02d}.json"


def load(seed: int, directory: pathlib.Path = DEFAULT_DIR) -> List[str]:
    record = json.loads(path_for(seed, directory).read_text())
    return record["smiles"]


def manifest(seed: int, directory: pathlib.Path = DEFAULT_DIR) -> Dict[str, Any]:
    record = json.loads(path_for(seed, directory).read_text())
    return {k: v for k, v in record.items() if k != "smiles"}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--pool",
        type=pathlib.Path,
        required=True,
        help="the molecule pool to sample from: one SMILES per line, or a "
        "parquet/CSV with a `smiles` column. The reported populations were "
        "sampled from a PubChem export, not redistributed here.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 9)))
    parser.add_argument(
        "--size", type=int, default=120, help="PMO/MOLLEO standard population size"
    )
    parser.add_argument("--dir", type=pathlib.Path, default=None)
    parser.add_argument(
        "--no-alerts",
        action="store_true",
        help="also reject molecules matching any alert in the frozen set, "
        "topping up from the same permutation. Defaults --dir to "
        "data/start_populations_alert_filtered so the standard populations "
        "cannot be overwritten by accident.",
    )
    args = parser.parse_args()

    directory = args.dir or (ALERT_FILTERED_DIR if args.no_alerts else DEFAULT_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    pool = read_pool(args.pool)
    for seed in args.seeds:
        smiles = build(seed, args.size, pool, exclude_alerts=args.no_alerts)
        record = {
            "seed": seed,
            "size": len(smiles),
            "source": args.pool.name,
            "filter": f"contains {PHENOL_SMARTS}, canonicalised, deduplicated",
            "hash": content_hash(smiles),
            "smiles": smiles,
        }
        if args.no_alerts:
            record["filter"] += "; no match against any alert in the frozen set"
            record["alerts_file_hash"] = json.loads(ALERTS_PATH.read_text())["hash"]
        target = path_for(seed, directory)
        target.write_text(json.dumps(record, indent=1))
        print(
            f"seed {seed:2d}: {len(smiles):3d} molecules  hash {record['hash']}  -> {target.name}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
