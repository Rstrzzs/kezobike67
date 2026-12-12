"""Select and reproduce the compact weather ensemble."""

import argparse
import json
import numpy as np
import pandas as pd
from src.pipeline import ROOT, OPEN, TARGET, check_submission
from experiments.target60.run import component as previous_component, mae
from .inputs import matrix, exposure, compact, cycle
from .model import predict

OLD = ["rain", "product", "rich", "split"]
FEATURES = dict(
    gated=matrix,
    parallel=matrix,
    avg=exposure,
    exposure=exposure,
    relative=matrix,
    delta=matrix,
    embed=compact,
    long=compact,
    custom=cycle,
    season=cycle,
)
CONFIG = ROOT / "configs/compact_weather.json"
REPORT = ROOT / "reports/compact_weather_validation.json"
OUTPUT = ROOT / "submissions/submission_compact_weather.csv"


def component(a, b, tr, va, k):
    if k in OLD:
        return previous_component(a, b, tr, va, k)[3].astype(float)
    name, index = k.split("_")
    x, z = FEATURES[name](a, b)
    assert all(np.isfinite(arr).all() for arr in x)
    q = predict(x, z, a[TARGET].to_numpy(), tr, va, name, 6)
    return q[int(index) : int(index) + 2].astype(float).mean(0)


def correct(q):
    return np.maximum(1.012 * q - 4, 0)


def optimize(a, f, parts):
    y = a[TARGET].to_numpy()
    dev = np.array(f["development_indices"])
    x = np.array(list(parts.values()))
    assert np.isfinite(x[:, dev]).all()

    def fit(ix, n):
        values = x[:, ix]
        total = np.zeros(len(ix))
        counts = np.zeros(len(x))
        for step in range(1, n + 1):
            k = np.argmin(abs(correct((total + values) / step) - y[ix]).mean(1))
            total += values[k]
            counts[k] += 1
        return counts / n

    rows = []
    for n in (8, 12, 16):
        held = np.zeros(len(y))
        for g in f["folds"]:
            va = g["valid"]
            held[va] = correct(fit(np.setdiff1d(dev, va), n) @ x[:, va])
        weights = fit(dev, n)
        q = correct(weights @ x)
        rows.append(
            dict(
                steps=n,
                weights={k: float(w) for k, w in zip(parts, weights) if w},
                cv_mae=mae(y[dev], q[dev]),
                weight_crossfit_mae=mae(y[dev], held[dev]),
                fold_mae=[mae(y[g["valid"]], q[g["valid"]]) for g in f["folds"]],
            )
        )
    # Prefer the smallest blend within 0.05 of the lowest cross-fitted weight MAE.
    best = min(r["weight_crossfit_mae"] for r in rows)
    return next(r for r in rows if r["weight_crossfit_mae"] <= best + 0.05)


def select(a, b, f):
    from src.histogram_variants import current_data

    y = a[TARGET].to_numpy()
    parts = {"extended": current_data(a, y, f)[2]}
    for k in OLD + list(FEATURES):
        if k not in OLD:
            x, z = FEATURES[k](a, b)
        for g in f["folds"]:
            tr, va = g["train"], g["valid"]
            if k in OLD:
                parts.setdefault(k, np.full(len(a), np.nan))[va] = component(
                    a, b, tr, va, k
                )
            else:
                q = predict(x, z, y, tr, va, k, 6).astype(float)
                for j in (0, 2):
                    parts.setdefault(f"{k}_{j}", np.full(len(a), np.nan))[va] = q[
                        j : j + 2
                    ].mean(0)
    cfg = optimize(a, f, parts)
    CONFIG.write_text(json.dumps(cfg, indent=2) + "\n")
    print(cfg)


def blend(a, b, tr, va, base, cfg):
    p = base * cfg["weights"].get("extended", 0)
    for k, w in cfg["weights"].items():
        if k != "extended":
            p += w * component(a, b, tr, va, k)
            print(k, flush=True)
    return correct(p)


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
        prev = json.loads((ROOT / "reports/factor_weather_validation.json").read_text())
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
