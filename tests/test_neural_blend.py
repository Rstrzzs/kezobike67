"""Checks for the fixed-period Kaggle neural model."""

import json
import numpy as np
import pandas as pd
import pytest
from experiments.target70 import network
from experiments.target67 import net
from src.pipeline import ROOT, DAY, OPEN, TARGET


@pytest.fixture(scope="module")
def data():
    a = pd.read_csv(ROOT / "data/train.csv")
    b = pd.read_csv(ROOT / "data/test.csv")
    f = json.loads((ROOT / "reports/folds.json").read_text())["folds"][0]
    return a, b, f["train"], f["valid"]


@pytest.mark.parametrize("matrix", [network.matrix, net.climate, net.daylight])
def test_features_ignore_targets(data, matrix):
    a, b, tr, va = data
    x, z = matrix(a, b)
    np.testing.assert_array_equal(x, matrix(a.assign(**{TARGET: 0}), b)[0])
    assert x.shape[0] == len(a) + len(b)
    if matrix is network.matrix:
        assert x.shape[1] == 151
    assert np.isfinite(x).all()
    assert set(z.iloc[tr][DAY]).isdisjoint(z.iloc[va][DAY])


@pytest.mark.parametrize(
    "matrix,predict", [(network.matrix, network.predict), (net.daylight, net.predict)]
)
def test_validation_labels_and_closed_hours(data, matrix, predict):
    a, b, tr, va = data
    x, z = matrix(a, b)
    y = a[TARGET].to_numpy().copy()
    tr = tr[:650]
    va = va[:24]
    z.loc[va[0], OPEN] = "Нет"
    pred = predict(x, z, y, tr, va, 0.08, 1, 0.045, True)
    y[va] = 99999
    z.loc[va, TARGET] = 99999
    np.testing.assert_array_equal(pred, predict(x, z, y, tr, va, 0.08, 1, 0.045, True))
    assert (pred[:, 0] == 0).all()
    assert np.isfinite(pred).all() and (pred >= 0).all()
