"Repository data and artifact paths."

import pathlib

from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

PACKAGE_ROOT = pathlib.Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
ARTIFACTS = REPO_ROOT / "artifacts"
DATA = REPO_ROOT / "data"
