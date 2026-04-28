"""Shared pytest fixtures and config for the sionna-lecture test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Make ``src`` and ``app`` importable from tests without installing the package.
REPO_ROOT = Path(__file__).resolve().parent.parent
for path in (REPO_ROOT, REPO_ROOT / "src"):
    p = str(path)
    if p not in sys.path:
        sys.path.insert(0, p)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def has_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False
