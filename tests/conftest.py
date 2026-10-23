import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


PROVIDER_ENV = (
    "SUPERVISOR_BASE_URL",
    "SUPERVISOR_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_API_BASE",
    "OPENAI_API_KEY",
    "WORKER_BASE_URL",
    "WORKER_API_KEY",
    "WORKER_MODEL",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "SUPERVISOR_MODEL",
    "ORACLE_URL",
)


@pytest.fixture(autouse=True)
def hermetic_provider_env(monkeypatch):
    for name in PROVIDER_ENV:
        monkeypatch.delenv(name, raising=False)


START = [
    "Oc1ccccc1",
    "CC(C)(C)c1cc(O)ccc1O",
    "Oc1ccc(O)cc1",
    "CCOc1ccc(O)cc1",
    "Oc1ccc(CCN)cc1O",
    "COc1cc(O)ccc1",
    "Oc1cccc(O)c1",
    "CC(C)c1ccc(O)cc1",
    "Oc1ccc(C=O)cc1",
    "Cc1cc(O)ccc1O",
    "Oc1ccc(CC(=O)O)cc1",
    "OCc1ccc(O)cc1",
]


def fake_oracle(smiles_list):
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    hydroxyl = Chem.MolFromSmarts("[OX2H]")
    out = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            out.append({"smiles": smiles, "error": "invalid"})
            continue
        weight = Descriptors.MolWt(mol)
        n_oh = len(mol.GetSubstructMatches(hydroxyl))
        out.append(
            {
                "smiles": smiles,
                "LogKow": 1.0 + weight / 120.0,
                "SAScore": 1.5 + weight / 300.0,
                "Prob_RB": min(0.99, 0.02 + 0.15 * n_oh),
                "BDE": 105.0 - 4.0 * n_oh,
                "IP": 200.0 - weight / 8.0,
                "error": None,
            }
        )
    return out


@pytest.fixture
def oracle():
    return fake_oracle


@pytest.fixture
def port_factory():
    from agentic_ga.ga.inproc import InProcessGA, default_config

    def build(
        seed=7,
        population_size=30,
        offspring_size=20,
        max_unique_evals=600,
        config=None,
        **kwargs,
    ):
        return InProcessGA(
            START,
            seed=seed,
            config=config or default_config(),
            population_size=population_size,
            offspring_size=offspring_size,
            max_unique_evals=max_unique_evals,
            freq_log=50,
            patience=None,
            property_provider=fake_oracle,
            **kwargs,
        )

    return build
