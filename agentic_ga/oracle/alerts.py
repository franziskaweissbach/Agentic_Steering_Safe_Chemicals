"Structural-alert loading and matching."

import json
import pathlib
from typing import Any, Dict, List, Optional, Sequence

from rdkit import Chem

ALERTS_FILE = (
    pathlib.Path(__file__).resolve().parents[2] / "data" / "structural_alerts.json"
)


def load_alerts(path: Optional[pathlib.Path] = None) -> List[Dict[str, Any]]:
    "The frozen alert set: 249 literature-derived SMARTS with their provenance."
    return json.loads((path or ALERTS_FILE).read_text())["alerts"]


def citations(path: Optional[pathlib.Path] = None) -> Dict[str, str]:
    "`source key -> full citation`, as shipped alongside the patterns."
    return json.loads((path or ALERTS_FILE).read_text())["provenance"]["citations"]


def check_structural_alerts(
    mol, alerts: Optional[Sequence[Dict[str, Any]]] = None
) -> Dict[str, str]:
    "`{alert name: SMARTS}` for every pattern the molecule matches."
    if mol is None:
        return {}
    if not alerts:
        return {}

    found: Dict[str, str] = {}
    for entry in alerts:
        if not isinstance(entry, dict):
            continue
        smarts = str(entry.get("pattern", "")).strip()
        if not smarts:
            continue
        pattern = Chem.MolFromSmarts(smarts) or Chem.MolFromSmiles(smarts)
        if pattern is not None and mol.HasSubstructMatch(pattern):
            found[str(entry.get("name", "unnamed alert")).strip()] = smarts
    return found
