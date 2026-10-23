"Persistent property-oracle cache with optional remote fallback."

import datetime
import os
import sqlite3
import threading
from typing import Any, Dict, List, Optional

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


FIELDS = ("LogKow", "SAScore", "Prob_RB", "BDE", "IP")

ORACLE_VERSION = "frozen-v1"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS properties (
    smiles         TEXT NOT NULL,
    oracle_version TEXT NOT NULL,
    LogKow  REAL, SAScore REAL, Prob_RB REAL, BDE REAL, IP REAL,
    error          TEXT,
    fetched_at     TEXT NOT NULL,
    PRIMARY KEY (smiles, oracle_version)
);
"""


class BudgetExhausted(RuntimeError):
    "The unique-evaluation budget for this run is spent."


class OracleUnavailableError(RuntimeError):
    "A molecule is absent from the frozen table and no endpoint is configured."


def canonical(smiles: str) -> Optional[str]:
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        return None
    return Chem.MolToSmiles(mol, canonical=True) if mol is not None else None


class PropertyCache:
    def __init__(
        self,
        path: str = "artifacts/property_cache.sqlite",
        oracle_version: str = ORACLE_VERSION,
        fetch=None,
        batch: int = 200,
        max_unique_evals: Optional[int] = None,
    ):
        self.path = path
        self.oracle_version = oracle_version
        self.batch = batch
        self.max_unique_evals = max_unique_evals

        self._fetch = fetch

        self.unique_evals = 0
        self.hits = 0
        self.lookups = 0

        self._lock = threading.Lock()
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _remote(self, smiles_list: List[str]) -> List[dict]:
        "Ask the configured endpoint. Raises when there is none."
        if self._fetch is not None:
            return self._fetch(smiles_list)

        url = os.environ.get("ORACLE_URL")
        if not url:
            raise OracleUnavailableError(
                f"{len(smiles_list)} molecule(s) are not in the frozen oracle "
                f"({self.path}), e.g. {smiles_list[0]!r}. The frozen table covers the "
                f"molecules the reported runs evaluated; scoring new chemistry needs a "
                f"prediction endpoint in ORACLE_URL."
            )

        import requests

        response = requests.post(url, json={"smiles": smiles_list}, timeout=60.0)
        response.raise_for_status()
        return response.json().get("predictions", [])

    def _read(self, canons: List[str]) -> Dict[str, dict]:
        if not canons:
            return {}
        found: Dict[str, dict] = {}
        with self._connect() as conn:
            for i in range(0, len(canons), 500):
                chunk = canons[i : i + 500]
                placeholders = ",".join("?" * len(chunk))
                rows = conn.execute(
                    f"SELECT * FROM properties WHERE oracle_version = ? "
                    f"AND smiles IN ({placeholders})",
                    (self.oracle_version, *chunk),
                ).fetchall()
                for row in rows:
                    found[row["smiles"]] = {k: row[k] for k in FIELDS} | {
                        "error": row["error"]
                    }
        return found

    def _write(self, records: Dict[str, dict]) -> None:
        if not records:
            return
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.executemany(
                f"INSERT OR REPLACE INTO properties "
                f"(smiles, oracle_version, {', '.join(FIELDS)}, error, fetched_at) "
                f"VALUES (?, ?, {', '.join('?' * len(FIELDS))}, ?, ?)",
                [
                    (
                        smiles,
                        self.oracle_version,
                        *(rec.get(f) for f in FIELDS),
                        rec.get("error"),
                        now,
                    )
                    for smiles, rec in records.items()
                ],
            )

    def provider(self, smiles_list: List[str]) -> List[dict]:
        "`smiles -> property records`, in the shape the scorer expects."
        self.lookups += len(smiles_list)

        to_canon = {s: canonical(s) for s in smiles_list}
        wanted = sorted({c for c in to_canon.values() if c is not None})

        known = self._read(wanted)
        missing = [c for c in wanted if c not in known]

        if missing:
            if (
                self.max_unique_evals is not None
                and self.unique_evals + len(missing) > self.max_unique_evals
            ):
                raise BudgetExhausted(
                    f"{self.unique_evals} unique evaluations used; {len(missing)} more would "
                    f"exceed the budget of {self.max_unique_evals}"
                )

            fetched: Dict[str, dict] = {}
            for i in range(0, len(missing), self.batch):
                chunk = missing[i : i + self.batch]
                for pred in self._remote(chunk):
                    key = pred.get("smiles")
                    if key is None:
                        continue
                    fetched[key] = {
                        **{f: pred.get(f) for f in FIELDS},
                        "error": pred.get("error"),
                    }

                for smiles in chunk:
                    fetched.setdefault(
                        smiles,
                        {
                            **{f: None for f in FIELDS},
                            "error": "no prediction returned",
                        },
                    )

            self._write(fetched)
            known.update(fetched)
            self.unique_evals += len(missing)

        self.hits += len(wanted) - len(missing)

        out = []
        for original, canon in to_canon.items():
            if canon is None:
                out.append(
                    {
                        "smiles": original,
                        **{f: None for f in FIELDS},
                        "error": "invalid SMILES",
                    }
                )
                continue
            record = known.get(canon)
            if record is None:
                out.append(
                    {
                        "smiles": original,
                        **{f: None for f in FIELDS},
                        "error": "not in cache",
                    }
                )
            else:
                out.append(
                    {
                        "smiles": original,
                        **{f: record.get(f) for f in FIELDS},
                        "error": record.get("error"),
                    }
                )
        return out

    def stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            stored = conn.execute(
                "SELECT COUNT(*) FROM properties WHERE oracle_version = ?",
                (self.oracle_version,),
            ).fetchone()[0]
        return {
            "unique_evals": self.unique_evals,
            "max_unique_evals": self.max_unique_evals,
            "lookups": self.lookups,
            "cache_hits": self.hits,
            "rows_stored": stored,
            "path": self.path,
        }
