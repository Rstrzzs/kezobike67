"""Reproduce the neural blend for the competition's fixed day grid."""

import argparse
import json
import numpy as np
import pandas as pd
from src.pipeline import ROOT, OPEN, HOUR, TARGET, check_submission
from .network import matrix, predict

CONFIG = ROOT / "configs/neural_blend.json"
OUTPUT = ROOT / "submissions/submission_neural.csv"
SETTINGS = [(0, False), (0.045, True)]
WINDOWS = [[0], [1], [2], [3], [0, 1], [1, 2, 3], [0, 1, 2, 3]]


def score(y, p):
    return float(np.mean(abs(y - p)))


def select(x, z, y, a, f):
    from src.histogram_variants import current_data

    _, _, base = current_data(a, y, f)
    dev = np.array(f["development_indices"])
    preds = []
    for j, r in SETTINGS:
        blocks = np.full((4, len(a)), np.nan)
        for fold in f["folds"]:
            va = fold["valid"]
            q = predict(x, z, y, fold["train"], va, 0.08, 16, j, r)
            assert q.shape == (4, len(va)) and np.isfinite(q).all()
            blocks[:, va] = q
        preds.append(blocks)
    best = score(y[dev], base[dev])
    cfg = None
    for window in WINDOWS:
        u, v = [p[window].mean(0) for p in preds]
        for share in [0, 0.25, 0.5, 0.75, 1]:
            n = (1 - share) * u + share * v
            for weight in np.arange(1, 13) / 16:
                mix = base * (1 - weight) + n * weight
                mae = score(y[dev], mix[dev])
                if mae < best:
                    best = mae
                    cfg = dict(
                        window=window,
                        robust_share=share,
                        neural_weight=float(weight),
                        cv_mae=best,
                        previous_cv_mae=score(y[dev], base[dev]),
                        fold_mae=[
                            score(y[g["valid"]], mix[g["valid"]]) for g in f["folds"]
                        ],
                    )
    if not cfg:
        raise ValueError("No CV improvement")
    CONFIG.write_text(json.dumps(cfg, indent=2) + "\n")
    print(cfg, flush=True)


def blend(cfg, x, z, y, tr, va, base):
    share = cfg["robust_share"]
    weight = cfg["neural_weight"]
    result = (1 - weight) * base
    for fraction, (j, r) in zip([1 - share, share], SETTINGS):
        if fraction:
            q = predict(x, z, y, tr, va, 0.08, 16, j, r)
            result = result + weight * fraction * q[cfg["window"]].astype(float).mean(0)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["select", "validate", "submit"])
    args = parser.parse_args()
    a, b, sample = [
        pd.read_csv(ROOT / f"data/{name}.csv")
        for name in ["train", "test", "sample_submission"]
    ]
    f = json.loads((ROOT / "reports/folds.json").read_text())
    y = a[TARGET].to_numpy()
    x, z = matrix(a, b)
    assert np.isfinite(x).all()
    if args.action == "select":
        return select(x, z, y, a, f)
    cfg = json.loads(CONFIG.read_text())
    if args.action == "validate":
        from src.extended_holdout import extended_holdout

        base, _ = extended_holdout(a, f)
        va = f["holdout_indices"]
        q = blend(cfg, x, z, y, f["development_indices"], va, base)
        valid = a.iloc[va][HOUR].between(0, 23).to_numpy()
        report = dict(
            cfg,
            holdout_mae=score(y[va], q),
            previous_holdout_mae=score(y[va], base),
            valid_hour_mae=score(y[va][valid], q[valid]),
            previous_valid_hour_mae=score(y[va][valid], base[valid]),
            holdout_rows=len(va),
            reused_holdout=True,
            kaggle_mae=None,
        )
        print(report, flush=True)
        (ROOT / "reports/neural_validation.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        return
    old = pd.read_csv(ROOT / "submissions/submission_extended_ensemble.csv")
    check_submission(old, b, sample)
    base = old.set_index("id")[TARGET].loc[b.id].to_numpy()
    q = blend(cfg, x, z, y, np.arange(len(a)), np.arange(len(a), len(z)), base)
    assert (q[b[OPEN].eq("Нет")] == 0).all()
    sample_out = sample.copy()
    sample_out[TARGET] = sample_out.id.map(pd.Series(q, index=b.id))
    check_submission(sample_out, b, sample)
    sample_out.to_csv(OUTPUT, index=False)
    check_submission(pd.read_csv(OUTPUT), b, sample)


if __name__ == "__main__":
    main()
