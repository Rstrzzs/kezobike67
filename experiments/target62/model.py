"""Calendar and weather networks with optional rain and daily loss terms."""

import numpy as np
from src.pipeline import DAY, HOUR, TARGET, RAIN, OPEN
from src.demand_neighbors import daytype


def fit(x, y, tr, va, seed, mode):
    rng = np.random.default_rng(seed + 4062)
    ctx, wx, dry, rain, gate = x
    if mode == "gated":
        wx = dry
    use_rain = mode in ("gated", "parallel")

    if mode in ("exposure", "avg"):
        rng = np.random.default_rng(seed + 2031)
        ctx = ctx.copy()
        ctx[:, 24:31] *= 1.6
        ctx[:, 117:171] *= 0.7
    grouped = mode in ("delta", "relative")
    if grouped:
        rng = np.random.default_rng(seed + 861)
    if mode in ("embed", "long"):
        rng = np.random.default_rng(seed + 120)
    if mode in ("custom", "season"):
        rng = np.random.default_rng(seed + 333)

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

    dim = 1 if mode in ("gated", "exposure", "delta", "long", "custom") else 3
    c = layers([ctx.shape[1], 48, 32, dim])
    w = layers([wx.shape[1], 48, 32, dim])
    r = layers([rain.shape[1], 24, 12, 1]) if use_rain else []
    p = c + w + r
    m = [np.zeros_like(v) for v in p]
    v = [np.zeros_like(v) for v in p]
    target = (np.sqrt(y) / 24).astype("f")

    def model(ix, train):
        def noisy(a):
            r = a[ix]
            if train:
                r = r + rng.standard_normal(r.shape, dtype="f") * (
                    0.045 if mode in ("embed", "long", "season", "custom") else 0.025
                )
            return r

        a, ai, ad = forward(noisy(ctx), c)
        b, bi, bd = forward(noisy(wx), w)
        ca = 0.5 * a
        wb = 0.35 * b
        ca[:, 0] += 1
        wb[:, 0] += 1
        combined = (ca * wb).sum(axis=1)
        if use_rain:
            rain_pred, ri, rd = forward(noisy(rain), r)
            factor = 1 + gate[ix] * (0.35 * rain_pred[:, 0] - 0.2)
        else:
            factor = np.ones(len(ix), "f")
        q = combined * factor
        if not train:
            return np.maximum(q * 24, 0) ** 2
        e = q - target[ix]
        g = (e / np.sqrt(0.035**2 + e**2))[:, None]
        if grouped:
            # Robust within-day shape loss in addition to the hourly loss.
            residual = e.reshape(-1, 24)
            if mode == "delta":
                diff = np.diff(residual, axis=1)
                grad = diff / np.sqrt(0.025**2 + diff**2)
                extra = np.zeros_like(residual)
                extra[:, 1:] += grad
                extra[:, :-1] -= grad
            else:
                centered = residual - residual.mean(1, keepdims=True)
                grad = centered / np.sqrt(0.04**2 + centered**2)
                extra = grad - grad.mean(1, keepdims=True)
            g += 0.6 * extra.reshape(-1, 1)
        rg = (
            backward(0.35 * g * (combined * gate[ix])[:, None], r, ri, rd)
            if use_rain
            else []
        )
        g = g * factor[:, None]
        return (
            backward(0.5 * g * wb, c, ai, ad) + backward(0.35 * g * ca, w, bi, bd) + rg
        )

    step = 0
    ema = [v.copy() for v in p]
    for epoch in range(36):
        lr = 0.004 * (0.1 + 0.9 * (1 + np.cos(epoch * np.pi / 36)) / 2)
        if grouped:
            days = rng.permutation(tr.reshape(-1, 24))
            batches = [
                batch.flatten()
                for batch in np.array_split(days, max(1, len(days) // 5))
            ]
        else:
            batches = np.array_split(rng.permutation(tr), max(1, len(tr) // 128))
        for ix in batches:
            step += 1
            grads = model(ix, True)
            rate = np.float32(lr * np.sqrt(1 - 0.999**step) / (1 - 0.9**step))
            for k, grad in enumerate(grads):
                m[k] *= 0.9
                m[k] += 0.1 * grad
                v[k] *= 0.999
                v[k] += 0.001 * grad**2
                p[k] -= rate * m[k] / (np.sqrt(v[k]) + 1e-7)
                if mode in (
                    "avg",
                    "exposure",
                    "delta",
                    "relative",
                    "embed",
                    "long",
                    "custom",
                    "season",
                ):
                    ema[k] *= 0.98
                    ema[k] += 0.02 * p[k]
        if epoch in [11, 17, 25, 35]:
            if mode in (
                "avg",
                "exposure",
                "delta",
                "relative",
                "embed",
                "long",
                "custom",
                "season",
            ):
                before = [v.copy() for v in p]
                for param, mean in zip(p, ema):
                    param[:] = mean
                yield model(va, False)
                for param, orig in zip(p, before):
                    param[:] = orig
            else:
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
    if mode in ("delta", "relative"):
        ordered = z.iloc[tr].sort_values([DAY, HOUR])
        full = ordered.groupby(DAY)[HOUR].transform("size").eq(24)
        tr = ordered[full].index.to_numpy()
    assert not set(z.iloc[tr][DAY]) & set(z.iloc[va][DAY])
    p = np.mean([list(fit(x, y, tr, va, i, mode)) for i in range(seeds)], axis=0)
    p[:, z.iloc[va][OPEN].eq("Нет").to_numpy()] = 0
    return p
