"""Calendar scales and asymmetric weather changes around a trip."""

import numpy as np
import pandas as pd
from src.pipeline import DAY, HOUR, TEMP, HUM, RAIN, WIND, VIS, SOLAR, DEW
from src.demand_neighbors import daytype
from src.repaired_weather import build_reference
from experiments.target62.inputs import compact


def data(a, b, kind):
    (cal, wx, dry, rx, gate), z = compact(a, b)
    w = build_reference(a, b)
    d = z[DAY].to_numpy(int)
    h = z[HOUR].to_numpy(int)
    t = daytype(z)
    i = (d - 1) * 24 + h
    temp = w[TEMP].to_numpy()
    hum = w[HUM].to_numpy() / 100
    vis = w[VIS].to_numpy() / 20000
    sun = w[SOLAR].to_numpy()
    wind = w[WIND].to_numpy()
    r = w[RAIN].to_numpy()
    rain = np.log1p(r) + 0.75 * (r > 0)
    # Share information between hours under the same weather regime.
    rad = sun.reshape(365, 24)
    ceiling = (
        pd.DataFrame(rad)
        .rolling(45, center=True, min_periods=1)
        .max()
        .to_numpy()
        .ravel()
    )
    light = (sun + 0.10) / (ceiling + 0.18)
    # Absolute and hour-relative apparent temperature.
    vapor = hum * 6.105 * np.exp(17.27 * temp / (237.7 + temp))
    apparent = temp + 0.33 * vapor - 0.70 * wind - 4
    cols = []
    for v, sc in [(apparent, 13), (light, 0.9), (vis, 1.3), (hum, 0.55)]:
        daily = v.reshape(365, 24)
        typical = (
            pd.DataFrame(daily)
            .rolling(21, center=True, min_periods=1)
            .median()
            .to_numpy()
            .ravel()
        )
        cols.extend([(v[i] - typical[i]) / sc, (v[i] - daily.mean(1)[d - 1]) / sc])
    cols.extend(
        [
            np.clip((apparent[i] - 24) / 9, 0, 2),
            np.clip((3 - apparent[i]) / 12, 0, 2),
            np.clip((temp[i] - w[DEW].to_numpy()[i]) / 18, 0, 1.5),
        ]
    )
    for lag in (1, 3):
        prev = np.maximum(i - lag, 0)
        nxt = np.minimum(i + lag, len(r) - 1)
        for v, sc in [(light, 1.6), (temp, 10), (hum, 0.6), (vis, 1.8), (wind, 7)]:
            cols.extend([(v[i] - v[prev]) / sc, (v[nxt] - v[i]) / sc])
    if kind == "local":
        for lag in (1, 2, 4, 8):
            cols.extend(
                [
                    pd.Series(rain).ewm(halflife=lag).mean().to_numpy()[i],
                    pd.Series(rain[::-1]).ewm(halflife=lag).mean().to_numpy()[::-1][i],
                ]
            )
        cal[:, 117:171] *= 1.5
        cal = np.column_stack(
            [cal, 0.36 * np.exp(-(((d[:, None] - np.arange(0, 369, 4)) / 4) ** 2))]
        ).astype("f")
    elif kind == "broad":
        cal[:, 117:171] *= 0.2
        cal[:, 86:111] *= 0.85
        cal[:, 24:31] *= 1.6
        cols.extend([np.eye(3)[t] * 0.65, (h < 6) * 0.6])
    wx = np.column_stack([wx, *cols]).astype("f")
    return (cal, wx, dry, rx, gate), z


def response(a, b, kind):
    (cal, wx, dry, rx, gate), z = data(a, b, "plain")
    w = build_reference(a, b)
    d = z[DAY].to_numpy(int)
    h = z[HOUR].to_numpy(int)
    t = daytype(z)
    i = (d - 1) * 24 + h
    temp = w[TEMP].to_numpy()
    hum = w[HUM].to_numpy() / 100
    vis = w[VIS].to_numpy() / 20000
    sun = w[SOLAR].to_numpy()
    wind = w[WIND].to_numpy()
    r = w[RAIN].to_numpy()
    rain = np.log1p(r) + 0.75 * (r > 0)
    # Time-weighted weather leading up to and following the forecast hour.
    cols = []
    for lag in (1, 3, 8):
        cols.extend(
            [
                pd.Series(rain).ewm(halflife=lag).mean().to_numpy()[i],
                pd.Series(rain[::-1]).ewm(halflife=lag).mean().to_numpy()[::-1][i],
            ]
        )
    if kind == "heat":
        cal[:, 117:171] *= 1.6
        for v in [
            np.clip((temp - 25) / 10, 0, 2),
            np.clip((10 - temp) / 20, 0, 2),
            np.maximum((wind - 3) / 4, 0),
            rain,
        ]:
            for n in (6, 36):
                cols.append(pd.Series(v).rolling(n, min_periods=1).mean().to_numpy()[i])
            cols.append(v.reshape(365, 24).mean(1)[d - 1])
        for lag in (-1, 0, 1):
            j = np.clip(i + lag, 0, len(temp) - 1)
            cols.extend([(temp[j] - 15) / 25, (sun[j] - 0.8) / 3, (wind[j] - 2) / 6])
        cols.append((1 - vis[i]) * (1 - hum[i]))
        cols.append((t == 0) * (h > 16) * 0.6)
    if kind == "burst":
        # Calendar functions at a finer time scale than the parent.
        cal = np.column_stack(
            [cal, 0.65 * np.exp(-(((d[:, None] - np.arange(0, 369, 3)) / 3.5) ** 2))]
        ).astype("f")
        for v, sc in [(hum, 0.65), (temp, 15), (sun, 2), (vis, 1.3)]:
            v = v.reshape(365, 24)
            for n in [3, 9]:
                avg = (
                    pd.DataFrame(v)
                    .rolling(n, center=True, min_periods=1)
                    .mean()
                    .to_numpy()
                )
                cols.append((v - avg)[d - 1, h] / sc)
    return (cal, np.column_stack([wx, *cols]).astype("f"), dry, rx, gate), z


def neighborhood(a, b, kind):
    (cal, wx, dry, rx, gate), z = data(a, b, "plain")
    w = build_reference(a, b)
    d = z[DAY].to_numpy(int)
    h = z[HOUR].to_numpy(int)
    i = (d - 1) * 24 + h
    cols = []
    # Typical conditions at the same hour on other days of the local window.
    for c, scale in [(TEMP, 12), (HUM, 45), (VIS, 22000), (SOLAR, 2.4), (WIND, 6)]:
        v = w[c].to_numpy().reshape(365, 24)
        if kind == "fine":
            for n in (3, 7):
                days = pd.DataFrame(v)
                other = (days.rolling(n, center=True, min_periods=1).sum() - days) / (
                    days.rolling(n, center=True, min_periods=1).count() - 1
                )
                cols.append((v - other.to_numpy())[d - 1, h] / scale)
        else:
            for shift in (-1, 1):
                cols.append(
                    0.65 * (v[d - 1, h] - v[np.clip(d - 1 + shift, 0, 364), h]) / scale
                )
    rain = w[RAIN].to_numpy()
    wet = np.log1p(rain) + 0.75 * (rain > 0)
    for lag in (1, 3, 8):
        cols.extend(
            [
                pd.Series(wet).ewm(halflife=lag).mean().to_numpy()[i],
                pd.Series(wet[::-1]).ewm(halflife=lag).mean().to_numpy()[::-1][i],
            ]
        )
    if kind == "fine":
        cal[:, 117:171] *= 1.6
        cal = np.column_stack(
            [cal, 0.65 * np.exp(-(((d[:, None] - np.arange(0, 369, 3)) / 2.2) ** 2))]
        ).astype("f")
    else:
        cal[:, 117:171] *= 1.7
        cal = np.column_stack(
            [cal, 0.65 * np.exp(-(((d[:, None] - np.arange(1, 369, 4)) / 4.5) ** 2))]
        ).astype("f")
        # Slow changes in the sensitivity to weather throughout the year.
        cols.append(0.45 * np.exp(-(((d[:, None] - np.arange(2, 375, 12)) / 14) ** 2)))
    return (cal, np.column_stack([wx, *cols]).astype("f"), dry, rx, gate), z
