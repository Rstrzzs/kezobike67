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


@pytest.mark.parametrize("name", ["rain", "product", "rich", "split"])
def test_factor_blend_ignores_held_out_targets(data, name):
    from experiments.target60.run import component

    a, b, tr, va = data
    tr, va = tr[:650], va[:36]
    a = a.copy()
    a.loc[va[0], OPEN] = "Нет"
    q = component(a, b, tr, va, name, seeds=1)
    a.loc[va, TARGET] = 100000
    np.testing.assert_array_equal(q, component(a, b, tr, va, name, seeds=1))
    assert q.shape == (4, len(va))
    assert (q[:, 0] == 0).all()
    assert np.isfinite(q).all() and (q >= 0).all()


def test_factor_ensemble_config():
    from experiments.target60.run import CONFIG, KINDS, adjust

    cfg = json.loads(CONFIG.read_text())
    weights = cfg["weights"]
    assert set(weights) == {"extended", *KINDS}
    assert min(weights.values()) >= 0 and sum(weights.values()) == 1
    assert all(v < u for v, u in zip(cfg["fold_mae"], cfg["raw_fold_mae"]))
    result = adjust(
        np.array([0.0, 1.0, 1000.0]), cfg["slope"], cfg["offset"], cfg["power"]
    )
    np.testing.assert_allclose(result, [0.0, 0.0, 1008.0])


@pytest.mark.parametrize("name", ["avg_0", "embed_2"])
def test_compact_weather_no_label_leakage(data, name):
    from experiments.target62.run import FEATURES
    from experiments.target62.model import predict

    a, b, tr, va = data
    mode = name.split("_")[0]
    aa = a.copy()
    va = va[:36]
    tr = tr[:650]
    aa.loc[va[0], OPEN] = "Нет"

    def fit():
        x, z = FEATURES[mode](aa, b)
        assert all(np.isfinite(v).all() for v in x)
        return predict(x, z, aa[TARGET].to_numpy(), tr, va, mode, 1)

    q = fit()
    aa.loc[va, TARGET] = 100000
    np.testing.assert_array_equal(q, fit())
    assert q.shape == (4, len(va))
    assert np.isfinite(q).all() and (q >= 0).all() and (q[:, 0] == 0).all()


def test_compact_selector_ignores_holdout(data):
    from experiments.target62.run import optimize

    a, *_ = data
    folds = json.loads((ROOT / "reports/folds.json").read_text())
    parts = {"low": np.full(len(a), 100.0), "high": np.full(len(a), 850.0)}
    result = optimize(a, folds, parts)
    aa = a.copy()
    aa.loc[folds["holdout_indices"], TARGET] = 100000
    assert optimize(aa, folds, parts) == result
    assert np.isclose(sum(result["weights"].values()), 1.0)


@pytest.mark.parametrize("kind", ["local", "heat", "burst"])
def test_local_features_and_prediction_ignore_validation_labels(data, kind):
    from experiments.target_60.run import component

    a, b, tr, va = data
    tr, va = tr[:650], va[:36]
    a = a.copy()
    a.loc[va[0], OPEN] = "Нет"
    pred = component(a, b, tr, va, kind, seeds=1)
    a.loc[va, TARGET] = 100000
    np.testing.assert_array_equal(pred, component(a, b, tr, va, kind, seeds=1))
    assert np.isfinite(pred).all() and (pred >= 0).all()
    assert pred.shape == (4, len(va)) and (pred[:, 0] == 0).all()


def test_local_selection_does_not_use_holdout(data):
    from experiments.target_60.run import choose

    a, *_ = data
    folds = json.loads((ROOT / "reports/folds.json").read_text())
    parts = {"parent": np.full(len(a), 150.0), "candidate": np.full(len(a), 720.0)}
    result = choose(a, folds, parts)
    copy = a.copy()
    copy.loc[folds["holdout_indices"], TARGET] = 100000
    assert choose(copy, folds, parts) == result
    assert np.isclose(sum(result["weights"].values()), 1.0)
