"Campaign trace and manifest persistence."

import dataclasses
import hashlib
import json
import os
import pathlib
import subprocess
import sys
from typing import Any, Dict, Optional


def content_hash(obj: Any) -> str:
    "Stable short hash of any JSON-serialisable object."
    blob = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def file_hash(path: os.PathLike) -> Optional[str]:
    try:
        return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()[:16]
    except OSError:
        return None


def git_commit(repo: Optional[pathlib.Path] = None) -> Dict[str, Any]:
    "Return the Git commit and working-tree state."
    repo = repo or pathlib.Path(__file__).resolve().parents[3]

    def run(*args):
        try:
            return subprocess.run(
                ("git", "-C", str(repo)) + args,
                capture_output=True,
                text=True,
                timeout=15,
            ).stdout.strip()
        except Exception:
            return ""

    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(run("status", "--porcelain")),
    }


def library_versions() -> Dict[str, str]:
    import numpy
    import rdkit

    versions = {
        "python": sys.version.split()[0],
        "rdkit": rdkit.__version__,
        "numpy": numpy.__version__,
    }
    try:
        import mol_ga

        versions["mol_ga"] = getattr(mol_ga, "__version__", "unknown")
    except Exception:
        pass
    return versions


def _plain(obj: Any) -> Any:
    "Convert dataclasses and sets to JSON-compatible values."
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _plain(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


class Trace:
    def __init__(
        self,
        directory: os.PathLike,
        arm: str,
        seed: int,
        config: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ):
        self.dir = pathlib.Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.arm = arm
        self.seed = seed
        self.round = 0
        self._events = 0

        self.trace_path = self.dir / "trace.jsonl"
        self.manifest_path = self.dir / "manifest.json"

        self.manifest: Dict[str, Any] = {
            "arm": arm,
            "seed": seed,
            "git": git_commit(),
            "libraries": library_versions(),
            "config_hash": content_hash(config or {}),
            "config": _plain(config or {}),
            **(_plain(extra) if extra else {}),
        }
        self._write_manifest()

        self.trace_path.write_text("")

    def _write_manifest(self) -> None:
        self.manifest_path.write_text(json.dumps(self.manifest, indent=2, default=str))

    def event(self, kind: str, **payload: Any) -> None:
        record = {
            "i": self._events,
            "round": self.round,
            "kind": kind,
            **_plain(payload),
        }
        self._events += 1
        with self.trace_path.open("a") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

    def start_round(self, index: int) -> None:
        self.round = index
        self.event("round_start")

    def finish(self, **results: Any) -> None:
        self.manifest["results"] = _plain(results)
        self.manifest["events"] = self._events
        self._write_manifest()
        self.event("campaign_end", **results)

    @staticmethod
    def read(directory: os.PathLike):
        path = pathlib.Path(directory) / "trace.jsonl"
        records = []
        with path.open() as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
