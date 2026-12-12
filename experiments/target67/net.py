"""Smooth networks on commute, calendar and weather features."""

import numpy as np
import pandas as pd
from src.pipeline import (
    DAY,
    HOUR,
    TARGET,
    WEEKDAY,
    WEEKDAYS,
    TEMP,
    HUM,
    RAIN,
    SNOW,
    SOLAR,
    WIND,
    VIS,
    OPEN,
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
    types = pd.Series(t, index=d).groupby(level=0).first()
    prev = types.reindex(np.maximum(1, d - 1)).to_numpy()
    nxt = types.reindex(np.minimum(365, d + 1)).to_numpy()
    work = t == 0
    cols = [
        np.eye(24)[h],
        np.eye(7)[week] * 0.35,
        np.eye(3)[t] * 0.65,
        work * 1.35,
        (prev == 0) * (h < 6) * 1.25,
        (nxt == 0) * (h >= 20) * 0.65,
        np.eye(48)[h + 24 * (t > 0)],
        (d - 180) / 130,
        np.exp(-(((d[:, None] - np.arange(0, 390, 16)) / 18) ** 2)) * 0.95,
    ]
    for k in (1, 2):
        cols.extend(
            [np.sin(h * k * np.pi / 12) * 0.75, np.cos(h * k * np.pi / 12) * 0.75]
        )
    for center in (8, 18):
        cols.append(np.exp(-(((h - center) / 1.1) ** 2)) * work * 1.75)
    for lag in (0, -1, 1, -2, 2, -3, 3):
        r = w.iloc[np.clip((d - 1) * 24 + h + lag, 0, len(w) - 1)]
        scale = [1, 0.72, 0.44, 0.28][abs(lag)]
        cols.extend(
            [
                scale * x.to_numpy()
                for x in [
                    (r[HUM] - 60) / 40,
                    (r[RAIN] > 0) * 1.4,
                    np.log1p(r[RAIN]) * 0.75,
                ]
            ]
        )
        if lag == 0:
            cols.extend(
                [
                    r[SOLAR].to_numpy() / 2,
                    (r[TEMP].to_numpy() - 12) / 10,
                    np.log1p(r[SNOW]).to_numpy(),
                    (r[WIND].to_numpy() - 2) / 5,
                    r[VIS].to_numpy() / 30000,
                ]
            )
    return np.column_stack(cols).astype("f"), z


def net(x, y, tr, va, seed, loss, jitter):
    rng = np.random.default_rng(seed + 100)
    sizes = [x.shape[1], 64, 48, 24, 1]
    params = []
    for i, j in zip(sizes, sizes[1:]):
        params.extend(
            [(rng.normal(size=(i, j)) * np.sqrt(2 / i)).astype("f"), np.zeros(j, "f")]
        )
    m = [np.zeros_like(v) for v in params]
    v = [np.zeros_like(v) for v in params]

    def forward(a):
        states = [a]
        deriv = []
        for j in range(0, 8, 2):
            a = a @ params[j] + params[j + 1]
            if j < 6:
                u = np.tanh(a)
                deriv.append(0.5 * (1 + u + a * (1 - u * u)))
                a = 0.5 * a * (1 + u)
            states.append(a)
        return states, deriv

    step = 0
    target = ((np.sqrt(y) - 23) / 12).astype("f")
    for epoch in range(32):
        lr = float(0.004 * (0.1 + 0.9 * (1 + np.cos(epoch * np.pi / 34)) / 2))
        for ix in np.array_split(rng.permutation(tr), len(tr) // 128):
            batch = x[ix]
            if jitter:
                batch = batch + rng.standard_normal(batch.shape, dtype="f") * jitter
            s, deriv = forward(batch)
            e = s[-1] - target[ix, None]
            g = e / np.sqrt(loss**2 + e**2)
            step += 1
            for j in reversed(range(4)):
                if j < 3:
                    g *= deriv[j]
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
                        * np.float32(np.sqrt(1 - 0.999**step) / (1 - 0.9**step))
                        * m[k]
                        / (np.sqrt(v[k]) + 1e-7)
                    )
        if epoch in [11, 17, 23, 31]:
            yield np.maximum(0, 23 + 12 * forward(x[va])[0][-1][:, 0]) ** 2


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


def climate(a, b):
    x, z = matrix(a, b)
    w = build_reference(a, b)
    d = z[DAY].to_numpy(int)
    h = z[HOUR].to_numpy(int)
    ix = (d - 1) * 24 + h
    cols = []
    for c, scale in [(TEMP, 8), (HUM, 40), (SOLAR, 1.8), (VIS, 27000)]:
        days = w[c].to_numpy().reshape(365, 24)
        typical = (
            pd.DataFrame(days).rolling(25, center=True, min_periods=1).mean().to_numpy()
        )
        cols.append((days - typical)[d - 1, h] / scale)
    rain = np.log1p(w[RAIN]) + 0.75 * (w[RAIN] > 0)
    for arr in [rain, rain[::-1]]:
        cols.append(
            arr.rolling(6, min_periods=1).mean().reindex(w.index).to_numpy()[ix]
        )
    for c, scale in [(TEMP, 18), (HUM, 55)]:
        v = w[c].to_numpy().reshape(365, 24)
        cols.append((v.max(1) - v.min(1))[d - 1] / scale)
    # Continuous seasonal change, finer scale near the query week.
    cols.append(0.45 * np.exp(-(((d[:, None] - np.arange(0, 375, 7)) / 7) ** 2)))
    return np.column_stack([x, *cols]).astype("f"), z


def daylight(a, b):
    x, z = climate(a, b)
    w = build_reference(a, b)
    d = z[DAY].to_numpy(int)
    h = z[HOUR].to_numpy(int)
    ix = (d - 1) * 24 + h
    sun = w[SOLAR].to_numpy().reshape(365, 24)
    ceiling = pd.DataFrame(sun).rolling(33, center=True, min_periods=1).max().to_numpy()
    clear = sun / (ceiling + 0.3)
    cols = [clear[d - 1, h], (ceiling[d - 1, h] > 0.15) * 0.6, sun.sum(1)[d - 1] / 25]
    for shift in (-2, -1, 1, 2):
        j = np.clip(ix + shift, 0, len(w) - 1)
        cols.extend([clear.flatten()[j] * 0.55, w[VIS].to_numpy()[j] / 55000])
    for c, scale in [(TEMP, 9), (HUM, 35), (WIND, 5)]:
        vals = w[c].to_numpy()
        cols.append((vals[ix] - vals[np.maximum(0, ix - 3)]) / scale)
    return np.column_stack([x, *cols]).astype("f"), z
