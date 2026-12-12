"""Fit competition-only networks and blend them with the extended tree ensemble."""

import argparse
import json
import itertools
import numpy as np
import pandas as pd
from src.pipeline import ROOT, OPEN, TARGET, check_submission
from .net import climate, daylight, predict

SPECS = [(climate, 0.045, 0.02), (climate, 0.08, 0.055), (daylight, 0.06, 0.035)]
CONFIG = ROOT / "configs/seasonal_neural.json"
REPORT = ROOT / "reports/seasonal_neural_validation.json"
OUTPUT = ROOT / "submissions/submission_seasonal_neural.csv"


def component(a, b, tr, va, k):
    fn, loss, jitter = SPECS[k]
    x, z = fn(a, b)
    assert np.isfinite(x).all()
    return predict(x, z, a[TARGET].to_numpy(), tr, va, loss, 12, jitter, True).astype(
        float
    )


def mae(y, q):
    return float(np.mean(np.abs(y - q)))


def select(a, b, f):
    from src.histogram_variants import current_data

    y = a[TARGET].to_numpy()
    base = current_data(a, y, f)[2]
    dev = f["development_indices"]
    blocks = np.full((len(SPECS), 4, len(a)), np.nan)
    for k in range(len(SPECS)):
        for g in f["folds"]:
            va = g["valid"]
            q = component(a, b, g["train"], va, k)
            assert q.shape == (4, len(va)) and np.isfinite(q).all()
            blocks[k][:, va] = q
    best = float("inf")
    for window in [[0], [1], [2], [3], [0, 1], [2, 3], [0, 1, 2, 3]]:
        parts = blocks[:, window, :].mean(1)
        for coeff in itertools.product(range(5), repeat=3):
            if sum(coeff) != 4:
                continue
            neural = np.array(coeff) @ parts / 4
            for bw in np.arange(0, 13) / 16:
                mix = bw * base + (1 - bw) * neural
                score = mae(y[dev], mix[dev])
                if score < best:
                    best = score
                    cfg = dict(
                        tree_weight=float(bw),
                        weights=[float((1 - bw) * c / 4) for c in coeff],
                        window=window,
                        cv_mae=best,
                        fold_mae=[
                            mae(y[g["valid"]], mix[g["valid"]]) for g in f["folds"]
                        ],
                    )
    CONFIG.write_text(json.dumps(cfg, indent=2) + "\n")
    print(cfg, flush=True)


def blend(a, b, tr, va, base, cfg):
    p = base * cfg["tree_weight"]
    for k, w in enumerate(cfg["weights"]):
        if w:
            p += w * component(a, b, tr, va, k)[cfg["window"]].mean(0)
    return p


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
        q = blend(a, b, f["development_indices"], va, base, cfg)
        prev = json.loads((ROOT / "reports/neural_validation.json").read_text())
        result = dict(
            cfg,
            holdout_mae=mae(a[TARGET].to_numpy()[va], q),
            holdout_rows=len(va),
            previous_holdout_mae=prev["holdout_mae"],
            previous_cv_mae=prev["cv_mae"],
            reused_holdout=True,
            kaggle_mae=None,
        )
        REPORT.write_text(json.dumps(result, indent=2) + "\n")
        print(result)
        return
    old = pd.read_csv(ROOT / "submissions/submission_extended_ensemble.csv")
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
