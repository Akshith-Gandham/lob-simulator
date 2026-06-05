from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(20260513)


@pytest.fixture
def tick_size() -> float:
    return 0.01
