"Scale predicted properties into the optimization objective."

import math
from typing import Any, Dict, List, Optional, Sequence

from rdkit import Chem

PHENOL_SMARTS = "[OH]c1ccccc1"

BDE_NO_ABSTRACTABLE_H = -10000.0
HARD_FAIL_SCORE = -1.0


class MissingPropertyError(RuntimeError):
    "A scoring component references a property that has no value."


DEFAULT_SCALE_SPEC: Dict[str, Dict[str, Any]] = {
    "Prob RB": {
        "kind": "ramp_up",
        "low": 0.20,
        "high": 0.80,
        "accept_saturation": True,
    },
    "SAScore": {
        "kind": "ramp_down",
        "low": 3.00,
        "high": 6.00,
        "accept_saturation": True,
    },
    "BDE": {"kind": "gaussian", "target": 80.0, "sigma": 8.0},
    "IP": {"kind": "gaussian", "target": 155.0, "sigma": 20.0},
    "LogKow": {
        "kind": "ramp_down",
        "low": 3.00,
        "high": 4.50,
        "accept_saturation": True,
    },
}


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def scale_property(value: float, shape: Dict[str, Any]) -> float:
    "Map a raw property value onto [0, 1]."
    kind = shape.get("kind", "gaussian")

    if kind == "gaussian":
        target = float(shape["target"])
        sigma = float(shape.get("sigma", 1.0)) or 1.0
        return math.exp(-0.5 * ((float(value) - target) / sigma) ** 2)

    low, high = float(shape["low"]), float(shape["high"])
    if high == low:
        return 1.0 if float(value) >= high else 0.0
    if kind == "ramp_up":
        return _clamp01((float(value) - low) / (high - low))
    if kind == "ramp_down":
        return _clamp01((high - float(value)) / (high - low))

    raise ValueError(f"unknown scaling kind: {kind!r}")


def scaled_breakdown(
    scoring_components: Sequence[Dict[str, Any]],
    prop_values: Dict[str, Any],
    spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    "Per-property scaled values, shared by the scorer and the population digest."
    spec = spec or DEFAULT_SCALE_SPEC
    out: Dict[str, float] = {}
    for component in scoring_components:
        prop_name = component.get("prop")
        shape = spec.get(prop_name)
        if shape is None:
            continue

        value = prop_values.get(prop_name)
        if value is None:
            raise MissingPropertyError(
                f"no value for {prop_name!r}; the scoring vector would be incomplete"
            )

        if prop_name == "BDE" and float(value) <= BDE_NO_ABSTRACTABLE_H + 1.0:
            out[prop_name] = 0.0
            continue

        out[prop_name] = scale_property(value, shape)
    return out


def prepare_patterns(
    sub_list: Sequence[Dict[str, Any]], is_unwanted: bool = False
) -> List[tuple]:
    "Compile substructure entries into `(pattern, value, is_percentage)` triples."
    compiled: List[tuple] = []
    for entry in sub_list or ():
        pattern_str = str(entry.get("pattern", "")).strip()
        weight_str = str(entry.get("weight", "")).strip()
        if not pattern_str:
            continue

        pattern = Chem.MolFromSmarts(pattern_str) or Chem.MolFromSmiles(pattern_str)
        if pattern is None:
            continue
        is_pct = "%" in weight_str
        try:
            magnitude = abs(float(weight_str.replace("%", "")) if weight_str else 0.0)
        except ValueError:
            continue
        compiled.append((pattern, -magnitude if is_unwanted else magnitude, is_pct))
    return compiled


def apply_substructure_adjustments(
    smiles: str,
    score: float,
    wanted: Sequence[Dict[str, Any]] = (),
    unwanted: Sequence[Dict[str, Any]] = (),
) -> float:
    "Apply the agent's SMARTS bonuses and penalties to one score."
    compiled = prepare_patterns(unwanted, is_unwanted=True) + prepare_patterns(wanted)
    if not compiled:
        return score

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return score

    for pattern, value, is_pct in compiled:
        if mol.HasSubstructMatch(pattern):
            score = score * (1 + value / 100) if is_pct else score + value
    return round(float(score), 4)


def calculate_scaled_score(
    smiles: str,
    scoring_components: Sequence[Dict[str, Any]],
    prop_values: Dict[str, Any],
    require_phenol: bool = True,
    wanted_substructures: Sequence[Dict[str, Any]] = (),
    unwanted_substructures: Sequence[Dict[str, Any]] = (),
    spec: Optional[Dict[str, Any]] = None,
) -> float:
    "The weighted mean of the scaled rewards, or `HARD_FAIL_SCORE`."
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return HARD_FAIL_SCORE
    if require_phenol and not mol.HasSubstructMatch(Chem.MolFromSmarts(PHENOL_SMARTS)):
        return HARD_FAIL_SCORE

    values = scaled_breakdown(scoring_components, prop_values, spec)
    if not values:
        return HARD_FAIL_SCORE

    weights = {}
    for component in scoring_components:
        name = component.get("prop")
        if name in values:
            weight = component.get("weight")
            weights[name] = 1.0 if weight is None else float(weight)

    total_weight = sum(weights.values())
    if total_weight <= 0:
        return HARD_FAIL_SCORE

    score = sum(values[name] * weights[name] for name in values) / total_weight
    score = apply_substructure_adjustments(
        smiles, score, wanted_substructures, unwanted_substructures
    )
    return round(float(score), 5)
