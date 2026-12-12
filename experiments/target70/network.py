"""Small neural networks for weather-conditioned daily demand profiles."""

import numpy as np
import pandas as pd
from src.pipeline import (
    DAY,
    HOUR,
    WEEKDAY,
    WEEKDAYS,
    HOLIDAY,
    TEMP,
    HUM,
    RAIN,
    WIND,
    VIS,
    SOLAR,
    SNOW,
    OPEN,
    TARGET,
)
from src.repaired_weather import build_reference, repair
from src.demand_neighbors import daytype


def matrix(a, b):
    w = build_reference(a, b)
    z = repair(pd.concat([a, b], ignore_index=True), w)
    h = z[HOUR].to_numpy(int)
    d = z[DAY].to_numpy(int)
    t = daytype(z)
    week = z[WEEKDAY].map(dict(zip(WEEKDAYS, range(7)))).to_numpy(int)
    cal = pd.Series(t, index=d).groupby(level=0).first()
    prev = cal.reindex(np.maximum(1, d - 1)).to_numpy()
    cols = [
        np.eye(24)[h] * 2,
        np.eye(7)[week] * 0.6,
        np.eye(3)[t],
        (t == 0) * 1.5,
        (prev == 0) * (h < 6),
        z[HOLIDAY].eq("Да") * 0.6,
        np.eye(48)[h + 24 * (t > 0)] * 1.3,
        (d - 180) / 130,
        np.exp(-(((d[:, None] - np.arange(0, 390, 21)) / 25) ** 2)) * 1.4,
    ]
    for k in (1, 2, 3):
        cols.extend(
            [np.sin(h * k * np.pi / 12) * 0.6, np.cos(h * k * np.pi / 12) * 0.6]
        )
    for center in (8, 18):
        cols.append(np.exp(-(((h - center) / 1.4) ** 2)) * (t == 0) * 2)
    for lag in (0, -1, 1, -2, 2, -4, 4):
        r = w.iloc[np.clip((d - 1) * 24 + h + lag, 0, len(w) - 1)]
        scale = {0: 1, 1: 0.65, 2: 0.4, 4: 0.25}[abs(lag)]
        cols.extend(
            [
                scale * x.to_numpy()
                for x in [
                    (r[HUM] - 60) / 35,
                    r[SOLAR] / 2,
                    (r[RAIN] > 0) * 1.5,
                    np.log1p(r[RAIN]),
                    (r[TEMP] - 12) / 15,
                ]
            ]
        )
        if lag == 0:
            cols.extend(
                [
                    np.log1p(r[SNOW]).to_numpy(),
                    (r[WIND].to_numpy() - 2) / 4,
                    r[VIS].to_numpy() / 30000,
                ]
            )
    return np.column_stack(cols).astype("f"), z


def net(x, y, tr, va, seed, loss, jitter):
    rng = np.random.default_rng(seed)
    sizes = [x.shape[1], 96, 64, 32, 1]
    params = []
    for i, j in zip(sizes, sizes[1:]):
        params.extend(
            [(rng.normal(size=(i, j)) * np.sqrt(2 / i)).astype("f"), np.zeros(j, "f")]
        )
    m = [np.zeros_like(v) for v in params]
    v = [np.zeros_like(v) for v in params]

    def forward(a):
        states = [a]
        for j in range(0, 8, 2):
            a = a @ params[j] + params[j + 1]
            if j < 6:
                a = np.maximum(a, 0.08 * a)
            states.append(a)
        return states

    step = 0
    target = ((np.sqrt(y) - 23) / 12).astype("f")
    for epoch in range(25):
        lr = 0.0025 * (0.1 + 0.9 * (1 + np.cos(epoch * np.pi / 180)) / 2)
        for ix in np.array_split(rng.permutation(tr), len(tr) // 128):
            batch = x[ix]
            if jitter:
                batch = batch + rng.standard_normal(batch.shape, dtype="f") * jitter
            s = forward(batch)
            e = s[-1] - target[ix, None]
            g = e / np.sqrt(loss**2 + e**2)
            step += 1
            for j in reversed(range(4)):
                if j < 3:
                    g *= np.where(s[j + 1] > 0, 1, 0.08)
                dw = s[j].T @ g
                db = g.sum(0)
                if j:
                    g = g @ params[2 * j].T
                for k, grad in [(2 * j, dw), (2 * j + 1, db)]:
                    m[k] *= 0.9
                    m[k] += 0.1 * grad
                    v[k] *= 0.999
                    v[k] += 0.001 * grad**2
                    params[k] -= (
                        lr
                        * np.sqrt(1 - 0.999**step)
                        / (1 - 0.9**step)
                        * m[k]
                        / (np.sqrt(v[k]) + 1e-7)
                    )
        if epoch in [9, 14, 19, 24]:
            yield np.maximum(0, 23 + 12 * forward(x[va])[-1][:, 0]) ** 2


def predict(x, z, y, tr, va, loss, seeds, jitter=0, robust=False):
    u = z.iloc[tr]
    tr = u[u[OPEN].eq("Да")].drop_duplicates([DAY, HOUR]).index.to_numpy()
    if robust:
        # Keep rain-affected commutes. Filter anomalous dry working days only in training.
        rows = z.iloc[tr]
        morning = rows[rows[HOUR].between(6, 11)]
        counts = morning.pivot(index=DAY, columns=HOUR, values=TARGET)
        ratio = (counts[7] + counts[8]) / (counts[10] + counts[11] + 1)
        dry = morning.groupby(DAY)[RAIN].max().eq(0)
        unusual = ratio[(ratio < 0.85) & dry].index
        tr = tr[~((daytype(rows) == 0) & rows[DAY].isin(unusual).to_numpy())]
    assert not set(z.iloc[tr][DAY]) & set(z.iloc[va][DAY])
    p = np.mean(
        [list(net(x, y, tr, va, i, loss, jitter)) for i in range(seeds)], axis=0
    )
    p[:, z.iloc[va][OPEN].eq("Нет").to_numpy()] = 0
    return p
