"""Calendar, fair-weather conditions and precipitation for the annual grid."""

import numpy as np
import pandas as pd
from src.pipeline import DAY, HOUR, TEMP, HUM, RAIN, WIND, VIS, SOLAR, SNOW
from src.demand_neighbors import daytype
from src.repaired_weather import build_reference
from experiments.target60.weather import windows


def matrix(a, b):
    x, z = windows(a, b, "air")
    w = build_reference(a, b)
    d = z[DAY].to_numpy(int)
    h = z[HOUR].to_numpy(int)
    t = daytype(z)
    i = (d - 1) * 24 + h
    assert x.shape[1] == 250
    cal = x[:, np.r_[0:117, 151:205, 121, 143, 205:207]]
    wcols = np.r_[24:34, 111:151, 205:250, 86:111, 0:24]
    wx = x[:, wcols]
    wx[:, -49:] *= 0.38
    # Include previous and following hours since rain can affect both trip legs.
    r = w[RAIN].to_numpy()
    wet = r > 0
    rain = 0.75 * wet + 0.55 * np.log1p(r)
    cols = []
    for lag in (0, -1, 1, -2, 2, -3, 3, -4, 4, -6, 6):
        j = np.clip(i + lag, 0, len(w) - 1)
        s = 1 / (1 + abs(lag) * 0.6)
        cols.extend(
            [
                s * rain[j],
                s * wet[j],
                s * (w[HUM].to_numpy()[j] - 65) / 35,
                s * w[SOLAR].to_numpy()[j] / 2,
                s * w[VIS].to_numpy()[j] / 20000,
            ]
        )
    for n in (3, 12):
        cols.extend(
            [
                pd.Series(rain).ewm(halflife=n).mean().to_numpy()[i],
                pd.Series(rain[::-1]).ewm(halflife=n).mean().to_numpy()[::-1][i],
            ]
        )
    cols.extend(
        [
            np.log1p(w[SNOW].to_numpy()[i]),
            (w[TEMP].to_numpy()[i] - 10) / 20,
            (t == 0) * 0.6,
            np.sin(h * np.pi / 12) * 0.5,
            np.cos(h * np.pi / 12) * 0.5,
            x[:, 115:117] * 0.5,
        ]
    )
    rain_x = np.column_stack(cols).astype("f")
    intensity = sum(
        rain[np.clip(i + lag, 0, len(rain) - 1)] * np.exp(-abs(lag) / 2)
        for lag in range(-8, 9)
    )
    gate = (1 - np.exp(-2 * intensity)).astype("f")
    # Remove explicit rain columns from weather when using a dedicated branch.
    rain_indices = np.r_[
        118, 119, 126, 127, 129, 130, 132, 133, 135, 136, 138, 139, 141, 142, 147, 148
    ]
    dry = wx[:, ~np.isin(wcols, rain_indices)]
    return (cal, wx, dry, rain_x, gate), z


def exposure(a, b):
    (cal, wx, dry, rx, gate), z = matrix(a, b)
    w = build_reference(a, b)
    d = z[DAY].to_numpy(int)
    h = z[HOUR].to_numpy(int)
    i = (d - 1) * 24 + h
    # Compare weather over commuting and recreational hours, not only at the given time.
    cols = []
    for c, offset, scale in [
        (TEMP, 12, 16),
        (HUM, 60, 55),
        (WIND, 2, 6),
        (SOLAR, 0, 3),
        (VIS, 10000, 24000),
        (RAIN, 0, 2),
    ]:
        v = w[c].to_numpy().reshape(365, 24)
        if c == RAIN:
            v = np.log1p(v) + (v > 0)
        norm = (v - offset) / scale
        for start, end in [(6, 10), (10, 17), (17, 22)]:
            cols.append(norm[:, start:end].mean(1)[d - 1])
        for lag in (1, 6):
            smooth = (
                pd.Series(norm.flatten())
                .rolling(2 * lag + 1, center=True, min_periods=1)
                .mean()
                .to_numpy()
            )
            cols.append((norm.flatten() - smooth)[i])
    # Daily thermal comfort and duration of daylight.
    temp = w[TEMP].to_numpy().reshape(365, 24)
    sun = w[SOLAR].to_numpy().reshape(365, 24)
    seasonal = (
        pd.DataFrame(sun).rolling(33, center=True, min_periods=1).max().to_numpy()
    )
    ccols = [
        (temp.min(1)[d - 1] - 8) / 20,
        (temp.max(1)[d - 1] - 17) / 20,
        (seasonal[d - 1] > 0.05).sum(1) / 12,
    ]
    for threshold in (0, 15, 25, 30):
        ccols.append(np.maximum(0, (temp[d - 1, h] - threshold) / 16))
    cal = np.column_stack([cal, *ccols]).astype("f")
    wx = np.column_stack([wx, *cols]).astype("f")
    return (cal, wx, dry, rx, gate), z


def compact(a, b):
    (cal, wx, dry, rx, gate), z = matrix(a, b)
    # Share a compact weather representation across hours.
    w = build_reference(a, b)
    d = z[DAY].to_numpy(int)
    h = z[HOUR].to_numpy(int)
    i = (d - 1) * 24 + h
    cols = []

    def series(col):
        return w[col].to_numpy()

    temp = series(TEMP)
    humid = series(HUM) / 100
    vis = series(VIS) / 20000
    rain = 0.9 * (series(RAIN) > 0) + 0.65 * np.log1p(series(RAIN))
    sun = series(SOLAR)
    potential = (
        pd.DataFrame(sun.reshape(365, 24))
        .rolling(31, center=True, min_periods=1)
        .max()
        .to_numpy()
        .flatten()
    )
    light = sun / (potential + 0.25)
    for lag in [0, -1, 1, -2, 2, -3, 3]:
        j = np.clip(i + lag, 0, len(w) - 1)
        weight = [1, 0.75, 0.45, 0.28][abs(lag)]
        cols.extend(
            [v[j] * weight for v in [rain, (humid - 0.6) * 2, light - 0.4, vis - 0.6]]
        )
    for v in [(temp - 10) / 12, (humid - 0.6) * 2, vis, light, series(WIND) / 5, rain]:
        for span in (4, 18):
            avg = (
                pd.Series(v).rolling(span, center=True, min_periods=1).mean().to_numpy()
            )
            cols.extend([avg[i] * 0.7, (v[i] - avg[i]) * 0.7])
    cols.extend(
        [
            np.log1p(series(SNOW)[i]),
            (temp[i] - 10) / 12,
            (1 - vis[i]) * (1 - humid[i]) * 2,
            series(WIND)[i] / 5,
            sun[i] / 2,
            cal[:, 31:35] * 0.8,
            cal[:, 111:117] * 0.7,
            cal[:, 0:24] * 0.32,
            cal[:, 86:111] * 0.5,
        ]
    )
    cal = cal.copy()
    cal[:, 24:31] *= 1.35
    cal[:, 117:171] *= 0.55
    return (cal, np.column_stack(cols).astype("f"), dry, rx, gate), z


def cycle(a, b):
    (cal, wx, dry, rx, gate), z = compact(a, b)
    d = z[DAY].to_numpy(int)
    h = z[HOUR].to_numpy(int)
    t = daytype(z)
    work = t == 0
    # Compare working hours, daytime leisure and late evenings explicitly.
    commute = (
        np.exp(-(((h - 8) / 1.4) ** 2)) + np.exp(-(((h - 18) / 1.2) ** 2))
    ) * work
    leisure = (~work) * np.exp(-(((h - 15) / 5) ** 2))
    weekly = cal[:, 24:31]
    cal = cal.copy()
    cal[:, 0:24] *= 0.75
    cal[:, 37:85] *= 0.65
    cal[:, 86:111] *= 1.35
    cal[:, 117:171] *= 0.7
    cal = np.column_stack(
        [
            cal,
            weekly * (h < 6)[:, None],
            weekly * (h >= 17)[:, None],
            np.eye(24)[h] * (t == 1)[:, None] * 0.32,
            leisure,
            np.exp(-(((d[:, None] - np.arange(0, 395, 35)) / 39) ** 2)) * 1.25,
        ]
    ).astype("f")
    past = h < 6
    w = build_reference(a, b)
    heat = w[TEMP].to_numpy().reshape(365, 24)
    typical = (
        pd.DataFrame(heat).rolling(15, center=True, min_periods=1).mean().to_numpy()
    )
    temp = heat[d - 1, h]
    diff = temp - typical[d - 1, h]
    humid = z[HUM].to_numpy() / 100
    cols = [commute, leisure, past * 0.65, diff / 10]
    for v in [temp / 20, diff / 10, humid]:
        cols.extend([v * commute, v * leisure])
    wx = np.column_stack([wx, *cols]).astype("f")
    return (cal, wx, dry, rx, gate), z
