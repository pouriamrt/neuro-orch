"""Shared pytest configuration. Object factories live in ``tests/factories.py``."""

import hashlib
from collections.abc import Iterator

import pytest

from neuro_orch.presets.calibration import packaged_path


@pytest.fixture(autouse=True, scope="session")
def _packaged_calibration_untouched() -> Iterator[None]:
    # The packaged calibration feeds the published benchmark fleet; no test may rewrite it.
    path = packaged_path()
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    yield
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before, f"a test modified {path}"
