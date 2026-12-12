"""Reproduce the local weather blend, without access to any test labels."""

import argparse
import json
import numpy as np
import pandas as pd
from src.pipeline import ROOT, OPEN, TARGET, check_submission
from experiments.target62 import run as parent
from experiments.target62.model import predict
from experiments.target60.run import mae
from .features import data, response, neighborhood

SPECS = dict(
    local=data,
    broad=data,
    heat=response,
    burst=response,
    fine=neighborhood,
    shift=neighborhood,
)
CONFIG = ROOT / "configs/local_weather.json"
OUTPUT = ROOT / "submissions/submission_local_weather.csv"
REPORT = ROOT / "reports/local_weather_validation.json"


def component(a, b, tr, va, k, seeds=6):
    x, z = SPECS[k](a, b, k)
    assert all(np.isfinite(arr).all() for arr in x)
    return predict(x, z, a[TARGET].to_numpy(), tr, va, "embed", seeds).astype(float)


def pool_from_blocks(base, blocks):
    parts = {"parent": base}
    for k in SPECS:
        for j in (0, 2):
            parts[f"{k}_{j}"] = blocks[k][j : j + 2].mean(0)
    return parts


def choose(a, f, parts):
    y = a[TARGET].to_numpy()
    dev = np.array(f["development_indices"])
    V = np.stack(list(parts.values()))
    assert np.isfinite(V[:, dev]).all()

    def fit(ix, n):
        total = np.zeros(len(ix))
        counts = np.zeros(len(V))
        for j in range(1, n + 1):
            m = np.argmin(abs((total + V[:, ix]) / j - y[ix]).mean(1))
            total += V[m, ix]
            counts[m] += 1
        return counts / n

    results = []
    for n in [4, 8, 12, 16]:
        weights = fit(dev, n)
        pred = weights @ V
        held = np.zeros(len(y))
        for g in f["folds"]:
            held[g["valid"]] = fit(g["train"], n) @ V[:, g["valid"]]
        results.append(
            dict(
                steps=n,
                weights={k: float(w) for k, w in zip(parts, weights) if w},
                cv_mae=mae(y[dev], pred[dev]),
                weight_crossfit_mae=mae(y[dev], held[dev]),
                fold_mae=[mae(y[g["valid"]], pred[g["valid"]]) for g in f["folds"]],
            )
        )
    return min(results, key=lambda r: r["weight_crossfit_mae"])


def select(a, b, f):
    from src.histogram_variants import current_data

    old = json.loads(parent.CONFIG.read_text())
    extended = current_data(a, a[TARGET].to_numpy(), f)[2]
    base = np.full(len(a), np.nan)
    blocks = {name: np.full((4, len(a)), np.nan) for name in SPECS}
    for g in f["folds"]:
        tr, va = g["train"], g["valid"]
        base[va] = parent.blend(a, b, tr, va, extended[va], old)
        for k in SPECS:
            blocks[k][:, va] = component(a, b, tr, va, k)
    cfg = choose(a, f, pool_from_blocks(base, blocks))
    CONFIG.write_text(json.dumps(cfg, indent=2) + "\n")
    print(cfg)


def blend(a, b, tr, va, base, cfg):
    weights = cfg["weights"]
    out = weights.get("parent", 0) * base
    for k in SPECS:
        if not any(f"{k}_{j}" in weights for j in (0, 2)):
            continue
        q = component(a, b, tr, va, k)
        for j in (0, 2):
            out += weights.get(f"{k}_{j}", 0) * q[j : j + 2].mean(0)
        print(k, flush=True)
    return out


def validate(a, b, f, base, cfg):
    va = f["holdout_indices"]
    prev = json.loads(parent.REPORT.read_text())
    y = a[TARGET].to_numpy()[va]
    np.testing.assert_allclose(mae(y, base), prev["holdout_mae"], atol=1e-8, rtol=0)
    q = blend(a, b, f["development_indices"], va, base, cfg)
    result = dict(
        cfg,
        holdout_mae=mae(y, q),
        holdout_rows=len(va),
        previous_holdout_mae=prev["holdout_mae"],
        previous_cv_mae=prev["cv_mae"],
        reused_holdout=True,
        kaggle_mae=None,
    )
    REPORT.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["select", "validate", "submit"])
    mode = parser.parse_args().action
    a, b, sample = [
        pd.read_csv(ROOT / f"data/{s}.csv")
        for s in ["train", "test", "sample_submission"]
    ]
    f = json.loads((ROOT / "reports/folds.json").read_text())
    if mode == "select":
        return select(a, b, f)
    cfg = json.loads(CONFIG.read_text())
    if mode == "validate":
        from src.extended_holdout import extended_holdout

        base, _ = extended_holdout(a, f)
        va = f["holdout_indices"]
        old = json.loads(parent.CONFIG.read_text())
        previous = parent.blend(a, b, f["development_indices"], va, base, old)
        return validate(a, b, f, previous, cfg)
    old = pd.read_csv(ROOT / "submissions/submission_compact_weather.csv")
    check_submission(old, b, sample)
    base = old.set_index("id")[TARGET].loc[b.id].to_numpy()
    q = blend(a, b, np.arange(len(a)), np.arange(len(a), len(a) + len(b)), base, cfg)
    assert (q[b[OPEN].eq("Нет")] == 0).all()
    sub = sample.copy()
    sub[TARGET] = sub.id.map(pd.Series(q, index=b.id))
    check_submission(sub, b, sample)
    sub.to_csv(OUTPUT, index=False)
    check_submission(pd.read_csv(OUTPUT), b, sample)


if __name__ == "__main__":
    main()
