"""Fold-local weather analogs and normalized daily activity for rental prediction."""
from .pipeline import *
from .repaired_weather import repair
from .demand_neighbors import neighbor_features, daytype
from .profile_models import category_features
from .smooth import SmoothDemand

def analog_features(frame, observed):
    if len(frame) > 256:
        return pd.concat([analog_features(frame.iloc[i:i + 256], observed) for i in range(0, len(frame), 256)], ignore_index=True)
    qday = frame[DAY].to_numpy(dtype=float)
    rday = observed[DAY].to_numpy(dtype=float)
    gap = abs(qday[:, None] - rday)
    same_hour = frame[HOUR].to_numpy()[:, None] == observed[HOUR].to_numpy()
    metric = (gap / 45) ** 2
    for col, scale, log in [(TEMP, 10, False), (HUM, 35, False), (RAIN, 1.2, True), (SOLAR, 1.5, False), (WIND, 4, False), (SNOW, 1, True)]:
        query = frame[col].to_numpy(dtype=float)
        source = observed[col].to_numpy(dtype=float)
        if log:
            query = np.log1p(np.maximum(query, 0))
            source = np.log1p(np.maximum(source, 0))
        metric += ((query[:, None] - source) / scale) ** 2
    root = np.sqrt(observed[TARGET].to_numpy(dtype=float))
    out = {}
    for group in ['type', 'weekday']:
        same = daytype(frame)[:, None] == daytype(observed) if group == 'type' else frame[WEEKDAY].to_numpy()[:, None] == observed[WEEKDAY].to_numpy()
        distance = np.where(same_hour & same & (gap > 0) & (gap <= 90), metric, np.inf)
        count = min(15, len(observed))
        idx = np.argpartition(distance, count - 1, axis=1)[:, :count]
        rank = np.take_along_axis(distance, idx, axis=1).argsort(axis=1)
        idx = np.take_along_axis(idx, rank, axis=1)
        d = np.take_along_axis(distance, idx, axis=1)
        floor = np.where(np.isfinite(d[:, 0]), d[:, 0], 0)[:, None]
        for k in [3, 7, 15]:
            selected = idx[:, :k]
            dist = d[:, :k]
            w = np.exp(-0.5 * (dist - floor))
            total = w.sum(axis=1)
            total = np.maximum(total, 1e-30)
            v = root[selected]
            mean = (w * v).sum(axis=1) / total
            std = np.sqrt((w * (v - mean[:, None]) ** 2).sum(axis=1) / total)
            days = (w * np.take_along_axis(gap, selected, axis=1)).sum(axis=1) / total
            for name, value in [('mean', mean), ('std', std), ('days', days)]:
                out[f'analog_{group}_{k}_{name}'] = np.where(w.sum(axis=1) > 0, value, -999)
        out['analog_' + group + '_distance'] = np.where(np.isfinite(d[:, 0]), d[:, 0], -999)
    return pd.DataFrame(out)

def neighbor_matrix(frame, context, weather, observed, with_analogs=False):
    fixed = repair(frame, weather)
    x = category_features(fixed, context)
    blocks = [x.reset_index(drop=True), neighbor_features(fixed, observed)]
    if with_analogs:
        blocks.append(analog_features(fixed, observed))
    return pd.concat(blocks, axis=1)

def fit_daily(frame, context, weather):
    z = repair(frame, weather)
    z = z[z[OPEN].eq('Да')].drop_duplicates([DAY, HOUR]).reset_index(drop=True)
    x = category_features(z, context)
    base = SmoothDemand().fit(x, z[TARGET].to_numpy())
    forecast = base.predict(x)
    residual = np.sqrt(z[TARGET].to_numpy()) - np.sqrt(np.maximum(forecast, 0))
    log_residual = np.log1p(z[TARGET].to_numpy()) - np.log1p(forecast)
    table = z[[DAY, HOUR, WEEKDAY, HOLIDAY]].copy()
    table['residual'] = residual
    table['log_residual'] = log_residual
    daily = table.groupby(DAY)[[WEEKDAY, HOLIDAY]].first()
    daily['root_all'] = table.groupby(DAY).residual.median()
    daily['log_all'] = table.groupby(DAY).log_residual.median()
    period = np.digitize(table[HOUR].to_numpy(), [7, 10, 17])
    table['period'] = period
    for k in range(4):
        daily['root_period' + str(k)] = table[table.period.eq(k)].groupby(DAY).residual.median()
    return (base, daily.reset_index().fillna(0))

def daily_features(frame, daily):
    cols = ['root_all', 'log_all'] + ['root_period' + str(k) for k in range(4)]
    values = daily[cols].to_numpy()
    delta = daily[DAY].to_numpy()[None, :] - frame[DAY].to_numpy()[:, None]
    gap = abs(delta)
    types = daytype(frame)[:, None] == daytype(daily)
    weekday = frame[WEEKDAY].to_numpy()[:, None] == daily[WEEKDAY].to_numpy()
    out = {}
    for grouping, match in [('type', types), ('weekday', weekday)]:
        for length in [3, 14]:
            weight = np.where(match & (gap > 0) & (gap <= 90), np.exp(-gap / length), 0)
            total = weight.sum(axis=1)
            mean = weight @ values / np.maximum(total, 1e-30)[:, None]
            for i, col in enumerate(cols):
                out[f'daily_{grouping}_{length}_{col}'] = np.where(total > 0, mean[:, i], -999)
    for direction in [-1, 1]:
        distance = np.where(types & (delta * direction > 0), gap, np.inf)
        ix = distance.argmin(axis=1)
        dist = distance[np.arange(len(frame)), ix]
        selected = values[ix]
        for i, col in enumerate(cols):
            out[f'daily_nearest_{direction}_{col}'] = np.where(dist <= 28, selected[:, i], -999)
        out[f'daily_nearest_{direction}_days'] = np.minimum(dist, 35)
    return pd.DataFrame(out)

def normalized_matrix(frame, context, weather, observed, base, daily):
    fixed = repair(frame, weather)
    x = neighbor_matrix(frame, context, weather, observed)
    root = np.sqrt(np.maximum(base.predict(category_features(fixed, context)), 0))
    return pd.concat([x.reset_index(drop=True), daily_features(fixed, daily), pd.DataFrame({'smooth_weather_root': root})], axis=1)

def extended_matrix(kind, frame, context, weather, observed, base=None, daily=None):
    if kind == 'analog':
        return neighbor_matrix(frame, context, weather, observed, with_analogs=True)
    if kind not in ['normalized', 'histogram']:
        raise ValueError('Unknown extended model: ' + kind)
    x = normalized_matrix(frame, context, weather, observed, base, daily)
    if kind == 'histogram':
        x = pd.concat([x, analog_features(repair(frame, weather), observed)], axis=1)
        x = x.replace(-999, np.nan)
    return x

class ExtendedCandidate:

    def __init__(self, model, kind, context, weather, observed, base=None, daily=None):
        self.model = model
        self.kind = kind
        self.context = context
        self.weather = weather
        self.observed = observed
        self.normalization = base
        self.daily = daily

    def predict(self, frame):
        if len(frame) > 256:
            return np.concatenate([self.predict(frame.iloc[i:i + 256]) for i in range(0, len(frame), 256)])
        x = extended_matrix(self.kind, frame, self.context, self.weather, self.observed, self.normalization, self.daily)
        return postprocess(np.maximum(self.model.predict(x.to_numpy()), 0) ** 2, frame)
