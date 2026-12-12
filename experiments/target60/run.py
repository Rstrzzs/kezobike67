"""Reproduce the two-branch weather blend for the fixed competition year."""

import argparse
import json
import numpy as np
import pandas as pd
from src.pipeline import ROOT, OPEN, TARGET, check_submission
from experiments.target67.net import daylight, predict as baseline
from .weather import windows, contrast
from .factor import predict

KINDS = ["air", "rain", "product", "latent", "rich", "split", "dust", "smooth"]
CONFIG = ROOT / "configs/factor_weather.json"
REPORT = ROOT / "reports/factor_weather_validation.json"
OUTPUT = ROOT / "submissions/submission_factor_weather.csv"


def component(a, b, tr, va, k, seeds=8):
    if k in ("product", "latent"):
        x, z = daylight(a, b)
    elif k in ("dust", "smooth"):
        x, z = contrast(a, b)
    else:
        x, z = windows(a, b, "rain" if k == "rain" else "air")
    assert np.isfinite(x).all()
    y = a[TARGET].to_numpy()
    if k in ("air", "rain"):
        return baseline(x, z, y, tr, va, 0.06, seeds, 0.035, True)
    return predict(x, z, y, tr, va, k, seeds)


def mae(y, q):
    return float(np.mean(np.abs(y - q)))


def optimize(a, f, base, blocks):
    # Greedy convex ensemble, with at most 16 slots and replacement.
    y = a[TARGET].to_numpy()
    dev = np.array(f["development_indices"])
    best = float("inf")
    for window in [[0, 1], [1, 2, 3], [2, 3], [0, 1, 2, 3], [3]]:
        parts = np.vstack([base, blocks[:, window, :].mean(1)])
        X = parts[:, dev]
        assert np.isfinite(X).all()
        counts = np.zeros(len(parts), dtype=int)
        total = np.zeros(len(dev))
        for m in range(1, 17):
            j = np.argmin(np.mean(abs((total + X) / m - y[dev]), axis=1))
            total += X[j]
            counts[j] += 1
        weights = counts / 16
        pred = weights @ parts
        score = mae(y[dev], pred[dev])
        if score < best:
            best = score
            cfg = dict(
                weights=dict(zip(["extended"] + KINDS, weights.tolist())),
                window=window,
                cv_mae=best,
                fold_mae=[mae(y[g["valid"]], pred[g["valid"]]) for g in f["folds"]],
            )
    # Require improvement in each development fold for a level correction.
    pred = cfg["weights"]["extended"] * base
    for i, name in enumerate(KINDS):
        pred += cfg["weights"][name] * blocks[i, cfg["window"], :].mean(0)
    raw = cfg["fold_mae"]
    cfg.update(raw_cv_mae=best, raw_fold_mae=raw, slope=0, offset=0, power=1)
    for power in [1, 1.5, 2]:
        for slope in range(0, 25, 4):
            for offset in [-8, -4, 0]:
                q = adjust(pred, slope, offset, power)
                score = mae(y[dev], q[dev])
                scores = [mae(y[g["valid"]], q[g["valid"]]) for g in f["folds"]]
                if score < cfg["cv_mae"] and all(i < j for i, j in zip(scores, raw)):
                    cfg.update(
                        cv_mae=score,
                        fold_mae=scores,
                        slope=slope,
                        offset=offset,
                        power=power,
                    )
    return cfg


def adjust(p, slope, offset, power):
    return np.maximum(p + slope * (p / 1000) ** power + offset, 0)


def select(a, b, f):
    from src.histogram_variants import current_data

    base = current_data(a, a[TARGET].to_numpy(), f)[2]
    blocks = np.full((len(KINDS), 4, len(a)), np.nan)
    for k, name in enumerate(KINDS):
        for g in f["folds"]:
            va = g["valid"]
            blocks[k][:, va] = component(a, b, g["train"], va, name)
    cfg = optimize(a, f, base, blocks)
    CONFIG.write_text(json.dumps(cfg, indent=2) + "\n")
    print(cfg)


def blend(a, b, tr, va, base, cfg):
    p = base * cfg["weights"]["extended"]
    for name in KINDS:
        w = cfg["weights"][name]
        if w:
            q = component(a, b, tr, va, name)
            p += w * q[cfg["window"]].astype(float).mean(0)
            print(name, flush=True)
    return adjust(p, cfg["slope"], cfg["offset"], cfg["power"])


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
        prev = json.loads(
            (ROOT / "reports/seasonal_neural_validation.json").read_text()
        )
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
