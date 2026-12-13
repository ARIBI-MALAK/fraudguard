"""Shared pytest fixtures.

``make_valid_frame`` builds a small, random DataFrame that merely *follows the ULB
schema* so the data-layer code can be tested quickly without the 150 MB CSV. It is a
test fixture - it is not real data and is never presented as such.
"""

from __future__ import annotations

import os

# Prevent API TestClient lifespan from wiping the real imports directory during the suite.
# Dedicated cleanup tests pass Settings(dataset_imports_clean_on_startup=True) explicitly.
os.environ["DATASET_IMPORTS_CLEAN_ON_STARTUP"] = "false"

import numpy as np
import pandas as pd
import pytest

from src.data.schema import EXPECTED_COLUMNS, FEATURE_COLUMNS


def make_valid_frame(n: int = 50, seed: int = 0, n_fraud: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    df["Time"] = np.arange(n, dtype="float64")
    df["Amount"] = rng.uniform(1, 500, size=n).round(2)
    df["Class"] = 0
    df.loc[:n_fraud - 1, "Class"] = 1
    return df[EXPECTED_COLUMNS]


@pytest.fixture
def valid_frame() -> pd.DataFrame:
    return make_valid_frame()


@pytest.fixture
def valid_csv(tmp_path, valid_frame):
    path = tmp_path / "creditcard.csv"
    valid_frame.to_csv(path, index=False)
    return path
