"Cache and run AiZynthFinder retrosynthesis searches."

import argparse
import hashlib
import json
import os
import pathlib
import sqlite3
import time
from typing import Dict, List, Optional, Sequence, Set

from agentic_ga import paths

ARTIFACTS = paths.ARTIFACTS
DEFAULT_CACHE = ARTIFACTS / "synthesis_cache.sqlite"


DEFAULT_CONFIG = pathlib.Path(os.environ.get("AIZYNTH_CONFIG", "aizynth-config.yml"))


DEFAULT_CONFIG_KEY = "aizynth-uspto-zinc-v1"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS synthesis (
    smiles       TEXT NOT NULL,
    config_hash  TEXT NOT NULL,
    is_solved    INTEGER,
    n_routes     INTEGER,
    n_steps      INTEGER,
    search_time  REAL,
    error        TEXT,
    solved_at    TEXT NOT NULL,
    PRIMARY KEY (smiles, config_hash)
);
"""


def config_key(config_path: Optional[pathlib.Path] = None) -> str:
    "The cache key for a search configuration."
    override = os.environ.get("AIZYNTH_CONFIG_KEY")
    if override:
        return override
    path = config_path or DEFAULT_CONFIG
    if path == DEFAULT_CONFIG or not path.exists():
        return DEFAULT_CONFIG_KEY
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


class SynthesisCache:
    def __init__(self, path: pathlib.Path = DEFAULT_CACHE, config_key: str = ""):
        self.path = pathlib.Path(path)
        self.config_key = config_key
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(self.path), timeout=60.0) as conn:
            conn.executescript(_SCHEMA)

    def known(self) -> Set[str]:
        with sqlite3.connect(str(self.path)) as conn:
            return {
                r[0]
                for r in conn.execute(
                    "SELECT smiles FROM synthesis WHERE config_hash = ?",
                    (self.config_key,),
                )
            }

    def store(self, smiles: str, **fields) -> None:
        with sqlite3.connect(str(self.path), timeout=60.0) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO synthesis "
                "(smiles, config_hash, is_solved, n_routes, n_steps, search_time, error, solved_at)"
                " VALUES (?,?,?,?,?,?,?,datetime('now'))",
                (
                    smiles,
                    self.config_key,
                    fields.get("is_solved"),
                    fields.get("n_routes"),
                    fields.get("n_steps"),
                    fields.get("search_time"),
                    fields.get("error"),
                ),
            )

    def lookup(self) -> Dict[str, dict]:
        with sqlite3.connect(str(self.path)) as conn:
            conn.row_factory = sqlite3.Row
            return {
                r["smiles"]: dict(r)
                for r in conn.execute(
                    "SELECT * FROM synthesis WHERE config_hash = ?", (self.config_key,)
                )
            }


def _run_files(root: pathlib.Path) -> List[pathlib.Path]:
    "Return reportable result files outside underscore-prefixed directories."
    out = []
    for path in sorted(root.glob("**/results.json")):
        if any(p.startswith("_") for p in path.relative_to(root).parts[:-1]):
            continue
        manifest = path.parent / "manifest.json"
        if not manifest.exists():
            continue
        cfg = json.loads(manifest.read_text()).get("config", {})
        if any(cfg.get(f) for f in ("dry_run", "scale_overridden")):
            continue
        out.append(path)
    return out


def collect_targets(
    root: pathlib.Path = ARTIFACTS, budgets: Sequence[int] = ()
) -> Set[str]:
    "Return unique molecules from both top-100 rankings of reportable runs."
    targets: Set[str] = set()
    for path in _run_files(root):
        payload = json.loads(path.read_text())
        for key in ("top_100", "top_100_live"):
            targets.update(smiles for smiles, _ in payload.get(key, []))
        for budget in budgets:
            targets.update(_top_at_budget(path.parent, budget))
    return targets


def _top_at_budget(run_dir: pathlib.Path, budget: int, top_k: int = 100) -> List[str]:
    "Return the top-k ranking at a specified evaluation budget."
    from agentic_ga.eval import objective_history

    molecules = objective_history.load_molecules(run_dir)

    if len(molecules) < budget:
        return []
    prefix = [m for m in molecules if int(m.get("index", 0)) <= budget]
    if len(prefix) < top_k:
        return []
    scores = objective_history.score_with(
        objective_history.config_at(run_dir, budget), prefix
    )
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [smiles for smiles, _ in ranked[:top_k]]


def merge_caches(
    destination: pathlib.Path, sources: Sequence[pathlib.Path], verbose: bool = True
) -> int:
    "Merge shard caches into the shared cache with one writer."
    destination.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(destination), timeout=60.0)
    conn.executescript(_SCHEMA)
    before = conn.execute("SELECT count(*) FROM synthesis").fetchone()[0]
    try:
        for source in sources:
            if not source.exists() or source.resolve() == destination.resolve():
                continue
            conn.execute("ATTACH DATABASE ? AS src", (str(source),))
            try:
                conn.execute(
                    "INSERT OR IGNORE INTO synthesis SELECT * FROM src.synthesis"
                )
                conn.commit()
            except sqlite3.OperationalError as exc:
                if "no such table" not in str(exc):
                    raise
            finally:
                conn.execute("DETACH DATABASE src")
        after = conn.execute("SELECT count(*) FROM synthesis").fetchone()[0]
    finally:
        conn.close()
    if verbose:
        print(
            f"merged {len(sources)} shard(s): {before} -> {after} rows (+{after - before})"
        )
    return after - before


def solve(
    targets: Sequence[str],
    cache: SynthesisCache,
    config_path: pathlib.Path = DEFAULT_CONFIG,
    limit: Optional[int] = None,
    verbose: bool = True,
    shard: int = 0,
    workers: int = 1,
) -> Dict[str, int]:
    "Solve uncached targets with resumable cache writes."
    import warnings

    warnings.filterwarnings("ignore")
    from aizynthfinder.aizynthfinder import AiZynthFinder

    todo = [s for s in sorted(targets) if s not in cache.known()]
    if workers > 1:
        todo = todo[shard::workers]
    if limit is not None:
        todo = todo[:limit]
    if not todo:
        return {"solved": 0, "attempted": 0, "remaining": 0}

    finder = AiZynthFinder(configfile=str(config_path))
    finder.expansion_policy.select_all()
    finder.filter_policy.select_all()
    finder.stock.select_all()

    stats = {"attempted": 0, "solved": 0, "failed": 0}
    for i, smiles in enumerate(todo, 1):
        started = time.time()
        try:
            finder.target_smiles = smiles
            finder.tree_search()
            finder.build_routes()
            s = finder.extract_statistics()
            solved = bool(s.get("is_solved"))
            cache.store(
                smiles,
                is_solved=int(solved),
                n_routes=int(s.get("number_of_routes", 0)),
                n_steps=int(s.get("number_of_steps", 0) or 0),
                search_time=time.time() - started,
            )
            stats["solved"] += int(solved)
        except Exception as exc:  # noqa: BLE001

            cache.store(
                smiles,
                is_solved=None,
                error=f"{type(exc).__name__}: {exc}"[:200],
                search_time=time.time() - started,
            )
            stats["failed"] += 1
        stats["attempted"] += 1
        if verbose and (i % 10 == 0 or i == len(todo)):
            rate = stats["solved"] / max(1, stats["attempted"])
            print(
                f"  {i}/{len(todo)}  solved {stats['solved']} ({rate:.0%})  "
                f"failed {stats['failed']}  {time.time()-started:.1f}s/mol",
                flush=True,
            )
    return stats


def report(
    root: pathlib.Path = ARTIFACTS, cache: Optional[SynthesisCache] = None
) -> List[dict]:
    "Report solved fractions for both rankings; uncached molecules are unknown."
    assert cache is not None
    known = cache.lookup()
    rows = []
    for path in _run_files(root):
        payload = json.loads(path.read_text())
        row = {"arm": payload["arm"], "seed": payload["seed"]}
        for key, label in (("top_100", ""), ("top_100_live", "_live")):
            mols = [s for s, _ in payload.get(key, [])]
            if not mols:
                continue
            have = [
                known[m]
                for m in mols
                if m in known and known[m]["is_solved"] is not None
            ]
            row[f"n{label}"] = len(mols)
            row[f"covered{label}"] = len(have)
            row[f"solved{label}"] = sum(h["is_solved"] for h in have)
            row[f"rate{label}"] = (
                (sum(h["is_solved"] for h in have) / len(have)) if have else None
            )
        rows.append(row)
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--artifacts", type=pathlib.Path, default=ARTIFACTS)
    parser.add_argument("--cache", type=pathlib.Path, default=DEFAULT_CACHE)
    parser.add_argument("--config", type=pathlib.Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--collect", action="store_true", help="count targets, solve nothing"
    )
    parser.add_argument(
        "--budget",
        type=int,
        action="append",
        default=None,
        dest="budgets",
        help="also target the top-100 as it stood at this many unique "
        "evaluations, for the budget-matched analysis. Repeatable. "
        "NEEDS THE PROPERTY-MODEL ENVIRONMENT (`gems`), because ranking a "
        "prefix means re-scoring it under the objective then in force; "
        "the `aizynth` environment has no XGBoost. Use --dump-targets "
        "there and --targets here.",
    )
    parser.add_argument(
        "--dump-targets",
        type=pathlib.Path,
        default=None,
        help="write the target list to this file, one SMILES per line, and "
        "exit. The `gems`-side half of the handoff described above.",
    )
    parser.add_argument(
        "--targets",
        type=pathlib.Path,
        default=None,
        help="union these SMILES (one per line) into the target set. The "
        "`aizynth`-side half. Every worker of a sharded solve must be "
        "given the SAME file, or the shards stride over different lists "
        "and their union has holes.",
    )
    parser.add_argument("--solve", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument(
        "--limit", type=int, default=None, help="max molecules to solve"
    )
    parser.add_argument(
        "--shard", type=int, default=0, help="this process index, 0-based"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="total parallel processes; each needs its own --cache",
    )
    parser.add_argument(
        "--merge",
        nargs="*",
        type=pathlib.Path,
        default=None,
        help="fold these shard caches into --cache and exit",
    )
    args = parser.parse_args(argv)

    key = config_key(args.config)
    if args.merge is not None:
        merge_caches(args.cache, args.merge)
        return 0
    cache = SynthesisCache(args.cache, key)
    targets = collect_targets(args.artifacts, budgets=tuple(args.budgets or ()))
    if args.targets:
        extra = {
            line.strip()
            for line in args.targets.read_text().splitlines()
            if line.strip()
        }
        print(
            f"targets file {args.targets.name}: {len(extra)} molecules, "
            f"{len(extra - targets)} not already collected"
        )
        targets |= extra
    if args.dump_targets:
        args.dump_targets.write_text("\n".join(sorted(targets)) + "\n")
        print(f"wrote {len(targets)} targets to {args.dump_targets}")
        return 0
    done = cache.known()
    print(f"config {args.config.name} hash {key}")
    if args.budgets:
        print(
            f"budgets {sorted(set(args.budgets))} (live ranking, objective in force at each)"
        )
    print(
        f"targets {len(targets)} | cached {len(targets & done)} | to solve {len(targets - done)}"
    )

    if args.collect and not (args.solve or args.report):
        return 0

    if args.solve:
        stats = solve(
            sorted(targets),
            cache,
            args.config,
            limit=args.limit,
            shard=args.shard,
            workers=args.workers,
        )
        print(
            f"attempted {stats['attempted']}, solved {stats['solved']}, failed {stats['failed']}"
        )

    if args.report:
        rows = report(args.artifacts, cache)
        print(
            f"\n{'arm':11} {'seed':>4} {'cov':>5} {'solved':>7} {'rate':>6} "
            f"{'covliv':>7} {'solvliv':>8} {'rateliv':>8}"
        )
        for r in rows:
            rate = f"{r['rate']:.0%}" if r.get("rate") is not None else "-"
            rl = f"{r['rate_live']:.0%}" if r.get("rate_live") is not None else "-"
            print(
                f"{r['arm']:11} {r['seed']:4d} {r.get('covered',0):5d} {r.get('solved',0):7d} "
                f"{rate:>6} {r.get('covered_live',0):7d} {r.get('solved_live',0):8d} {rl:>8}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
