"""Multi-scale weather features on the fixed annual grid."""

import numpy as np
import pandas as pd
from experiments.target67.net import daylight
from src.pipeline import DAY, HOUR, TEMP, HUM, WIND, VIS, RAIN, SOLAR, DEW
from src.repaired_weather import build_reference


def windows(a, b, mode):
    x, z = daylight(a, b)
    w = build_reference(a, b)
    d = z[DAY].to_numpy(int)
    h = z[HOUR].to_numpy(int)
    ix = (d - 1) * 24 + h
    cols = []
    if mode in ("air", "all"):
        # Low visibility when humidity is low can be a better proxy for haze.
        vis = w[VIS].to_numpy() / 20000
        hum = w[HUM].to_numpy() / 100
        haze = (1 - vis) * np.clip((0.96 - hum) / 0.4, 0, 1)
        for v, scale in [
            (vis, 0.8),
            (haze, 1.2),
            (hum, 1),
            (w[WIND].to_numpy() / 5, 0.7),
        ]:
            s = pd.Series(v)
            cols.append(scale * v)
            for span in (6, 24):
                avg = s.rolling(span, center=True, min_periods=1).mean().to_numpy()
                cols.extend([avg * scale, (v - avg) * scale])
        for c, scale in [(TEMP, 13), (HUM, 45), (VIS, 28000), (WIND, 6), (SOLAR, 3)]:
            v = w[c].to_numpy()
            for step in (1, 3):
                cols.append(
                    (
                        v[np.minimum(np.arange(len(v)) + step, len(v) - 1)]
                        - v[np.maximum(np.arange(len(v)) - step, 0)]
                    )
                    / scale
                )
        cols.append((w[TEMP] - w[DEW]).to_numpy() / 18)
    if mode in ("rain", "all"):
        r = w[RAIN].to_numpy()
        rain = (r > 0) * 0.8 + np.log1p(r) * 0.45
        for seq in [rain, rain[::-1]]:
            for length in (2, 8, 24):
                v = pd.Series(seq).ewm(halflife=length).mean().to_numpy()
                cols.append((v if seq is rain else v[::-1]) * 1.15)
        for c, scale in [(TEMP, 10), (HUM, 40), (SOLAR, 2), (VIS, 18000)]:
            v = w[c].to_numpy().reshape(365, 24)
            for shift in (-1, 1):
                diff = v - v[np.clip(np.arange(365) + shift, 0, 364)]
                cols.append(0.48 * diff.flatten() / scale)
            avg = v.mean(1)
            cols.append((v - avg[:, None]).flatten() / scale)
        for start, end in [(6, 10), (10, 17), (17, 22)]:
            v = rain.reshape(365, 24)[:, start:end]
            cols.append(np.repeat(v.mean(1), 24) * 0.8)
        for v in [rain, w[SOLAR].to_numpy() / 2]:
            cols.append(
                pd.Series(v).rolling(12, min_periods=1, center=True).max().to_numpy()
                * 0.35
            )
    return np.column_stack([x, np.column_stack(cols)[ix]]).astype("f"), z


def contrast(a, b):
    x, z = windows(a, b, "air")
    w = build_reference(a, b)
    d = z[DAY].to_numpy(int)
    h = z[HOUR].to_numpy(int)
    ix = (d - 1) * 24 + h
    cols = []
    # Distinguish damp air from a dry reduction in visibility.
    extinction = np.log(22000 / (2000 + w[VIS].to_numpy()))
    dry = extinction * np.sqrt(np.maximum(0, 1 - w[HUM].to_numpy() / 100))
    for v in [dry, w[TEMP].to_numpy() / 12, w[WIND].to_numpy() / 6]:
        for n in (12, 72):
            avg = pd.Series(v).rolling(n, center=True, min_periods=1).mean().to_numpy()
            cols.extend([avg * 0.65, (v - avg) * 0.8])
    for c, scale in [(TEMP, 15), (HUM, 60), (VIS, 27000), (SOLAR, 3)]:
        v = w[c].to_numpy().reshape(365, 24)
        for radius in (5, 55):
            avg = (
                pd.DataFrame(v)
                .rolling(radius, center=True, min_periods=1)
                .mean()
                .to_numpy()
            )
            cols.append(((v - avg) / scale).flatten())
    return np.column_stack([x, np.column_stack(cols)[ix]]).astype("f"), z
