"""Shared pytest setup for the PLANT tests.

The unit tests import the stage scripts in scripts/ as modules (multilabel_classify, learning2rank, rd_measure_sigma),
as they did when they lived in scripts/; several run their cases in fresh interpreters started in scripts/, because
the PLANT_* switches are read at import. Here, for the test session only:
  - scripts/ and the repository root (for xcube/) go first on sys.path, and the repository root first on PYTHONPATH,
    so that the code under test is this checkout's, also in the child interpreters;
  - Hugging Face libraries work offline (HF_HUB_OFFLINE=1 unless already set): no test downloads anything.
Everything runs on the CPU; no test needs a GPU.
"""
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"

for _p in (str(REPO), str(SCRIPTS)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)                     # scripts/ first, then the repository root
os.environ["PYTHONPATH"] = os.pathsep.join([str(REPO)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])
for _k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@pytest.fixture(scope="session")
def repo_root():
    """The repository root (holds xcube/, scripts/, tests/)."""
    return REPO


@pytest.fixture(scope="session")
def scripts_dir():
    """scripts/: the stage scripts, the launch wrappers and run_codiesp.sh."""
    return SCRIPTS
