"""Two branches for usual demand and local weather adjustment."""

import numpy as np
from src.pipeline import DAY, HOUR, TARGET, RAIN, OPEN
from src.demand_neighbors import daytype


def fit(x, y, tr, va, seed, mode):
    rng = np.random.default_rng(
        seed + 381 if mode in ("product", "latent") else seed + 734
    )
    # First 117 columns through commute peaks and the 54 weekly calendar bases.
    calendar = np.r_[0:117, 151:205]
    weather = np.r_[24:34, 111:151, 205 : x.shape[1]]
    if mode in ("rich", "split", "dust", "smooth"):
        # Temperature and daylight modulate the baseline, hour and season modulate weather effects.
        calendar = np.r_[calendar, 121, 143, 205:207]
        weather = np.r_[weather, 86:111, 0:24]
    ctx = x[:, calendar]
    wx = x[:, weather]
    if mode in ("rich", "split", "dust", "smooth"):
        wx = wx.copy()
        wx[:, -49:] *= 0.38
    if mode in ("dust", "smooth"):
        rng = np.random.default_rng(seed + 1330)
        ctx = ctx.copy()
        ctx[:, 117:171] *= 0.65
        wx[:, -49:] *= 1.6

    def layers(dims):
        params = []
        for i, j in zip(dims, dims[1:]):
            params.extend(
                [
                    (rng.normal(size=(i, j)) * np.sqrt(2 / i)).astype("f"),
                    np.zeros(j, "f"),
                ]
            )
        return params

    def forward(a, p):
        inputs = []
        deriv = []
        for j in range(0, len(p), 2):
            inputs.append(a)
            a = a @ p[j] + p[j + 1]
            if j < len(p) - 2:
                u = np.tanh(a)
                deriv.append(0.5 * (1 + u + a * (1 - u * u)))
                a = 0.5 * a * (1 + u)
        return a, inputs, deriv

    def backward(g, p, inputs, deriv):
        grads = []
        for j in reversed(range(len(inputs))):
            if j < len(deriv):
                g *= deriv[j]
            grads[0:0] = [inputs[j].T @ g, g.sum(0)]
            if j:
                g = g @ p[2 * j].T
        return grads

    dim = 1 if mode in ("product", "rich", "dust", "smooth") else 3
    c = layers([ctx.shape[1], 48, 32, dim])
    w = layers([wx.shape[1], 48, 32, dim])
    p = c + w
    m = [np.zeros_like(v) for v in p]
    v = [np.zeros_like(v) for v in p]
    target = (np.sqrt(y) / 24).astype("f")
    if mode == "smooth":
        target = np.cbrt(y / 576).astype("f")

    def model(ix, train):
        def noisy(a):
            r = a[ix]
            if train:
                r = r + rng.standard_normal(r.shape, dtype="f") * 0.025
            return r

        a, ai, ad = forward(noisy(ctx), c)
        b, bi, bd = forward(noisy(wx), w)
        ca = 0.5 * a
        wb = 0.35 * b
        ca[:, 0] += 1
        wb[:, 0] += 1
        q = (ca * wb).sum(axis=1)
        if not train and mode == "smooth":
            return np.maximum(q, 0) ** 3 * 576
        if not train:
            return np.maximum(q * 24, 0) ** 2
        e = q - target[ix]
        g = (e / np.sqrt(0.035**2 + e**2))[:, None]
        return backward(0.5 * g * wb, c, ai, ad) + backward(0.35 * g * ca, w, bi, bd)

    step = 0
    for epoch in range(36):
        lr = 0.004 * (0.1 + 0.9 * (1 + np.cos(epoch * np.pi / 36)) / 2)
        for ix in np.array_split(rng.permutation(tr), max(1, len(tr) // 128)):
            step += 1
            grads = model(ix, True)
            rate = np.float32(lr * np.sqrt(1 - 0.999**step) / (1 - 0.9**step))
            for k, grad in enumerate(grads):
                m[k] *= 0.9
                m[k] += 0.1 * grad
                v[k] *= 0.999
                v[k] += 0.001 * grad**2
                p[k] -= rate * m[k] / (np.sqrt(v[k]) + 1e-7)
        if epoch in [11, 17, 25, 35]:
            yield model(va, False)


def predict(x, z, y, tr, va, mode, seeds):
    u = z.iloc[tr]
    rows = u[u[OPEN].eq("Да")].drop_duplicates([DAY, HOUR])
    morning = rows[rows[HOUR].between(6, 11)]
    counts = morning.pivot(index=DAY, columns=HOUR, values=TARGET)
    ratio = (counts[7] + counts[8]) / (counts[10] + counts[11] + 1)
    dry = morning.groupby(DAY)[RAIN].max().eq(0)
    unusual = ratio[(ratio < 0.85) & dry].index
    tr = rows.index[~((daytype(rows) == 0) & rows[DAY].isin(unusual))].to_numpy()
    assert not set(z.iloc[tr][DAY]) & set(z.iloc[va][DAY])
    p = np.mean([list(fit(x, y, tr, va, i, mode)) for i in range(seeds)], axis=0)
    p[:, z.iloc[va][OPEN].eq("Нет").to_numpy()] = 0
    return p
