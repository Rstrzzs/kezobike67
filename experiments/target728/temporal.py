from src.pipeline import *
from src.demand_neighbors import daytype
from src.histogram_variants import current_data
import itertools, time
out = ROOT / 'reports'
a = pd.read_csv(ROOT / 'data/train.csv')
y = a[TARGET].to_numpy()
p = current_data(a, y, json.loads((ROOT / 'reports/folds.json').read_text()))[2]
f = json.loads((ROOT / 'reports/folds.json').read_text())
dev = np.asarray(f['development_indices'])
scope = dev[a.iloc[dev][HOUR].between(0, 23).to_numpy()]

def keys(frame, bucket, group):
    h = frame[HOUR].to_numpy(dtype=float)
    b = h if bucket == 'hour' else np.digitize(h, [7, 10, 17])
    g = daytype(frame) if group == 'type' else frame[WEEKDAY].map(dict(zip(WEEKDAYS, range(7)))).to_numpy()
    return np.stack([b, g], axis=1)

def fit_source(frame, values, forecast, bucket, group, relative):
    valid = frame[HOUR].between(0, 23) & frame[OPEN].eq('Да')
    z = frame.loc[valid].copy()
    k = keys(z, bucket, group)
    r = (values - forecast)[np.asarray(valid)]
    if relative:
        r = r / (np.maximum(forecast[np.asarray(valid)], 0) + 100)
    t = pd.DataFrame({'day': z[DAY].to_numpy(), 'bucket': k[:, 0], 'group': k[:, 1], 'r': r})
    t = t.groupby(['day', 'bucket', 'group'], as_index=False).r.median()
    t['r'] -= t.groupby(['bucket', 'group']).r.transform('median')
    return t

def shifts(frame, source, bucket, group, length, prior):
    k = keys(frame, bucket, group)
    result = np.zeros(len(frame))
    day = frame[DAY].to_numpy()
    for b, g in np.unique(k, axis=0):
        rows = np.flatnonzero((k[:, 0] == b) & (k[:, 1] == g))
        s = source[source.bucket.eq(b) & source.group.eq(g)]
        if not len(s):
            continue
        dist = abs(day[rows, None] - s.day.to_numpy())
        w = np.where(dist > 0, np.exp(-dist / length), 0)
        result[rows] = w @ s.r.to_numpy() / (w.sum(axis=1) + prior)
    return result
rows = []
best = float('inf')
start = time.time()
for bucket, group, relative in itertools.product(['hour', 'period'], ['type', 'weekday'], [False, True]):
    for length, prior in itertools.product([7, 21, 56], [4, 16]):
        corrections = np.zeros(len(a))
        for fold in f['folds']:
            va = np.asarray(fold['valid'])
            tr = np.setdiff1d(dev, va)
            source = fit_source(a.iloc[tr], y[tr], p[tr], bucket, group, relative)
            shift = shifts(a.iloc[va], source, bucket, group, length, prior)
            corrections[va] = shift * (np.maximum(p[va], 0) + 100 if relative else 1)
        for scale in [0.25, 0.5, 1]:
            q = postprocess(p + scale * corrections, a)
            r = dict(bucket=bucket, group=group, relative=relative, length=length, prior=prior, scale=scale, diagnostic_cv_mae=float(np.mean(abs(q[dev] - y[dev]))), valid_hour_cv_mae=float(np.mean(abs(q[scope] - y[scope]))), fold_mae=[float(np.mean(abs(q[z['valid']] - y[z['valid']]))) for z in f['folds']])
            rows.append(r)
            if r['valid_hour_cv_mae'] < best:
                best = r['valid_hour_cv_mae']
rows.sort(key=lambda r: r['valid_hour_cv_mae'])
(out / 'target728_temporal_selection.json').write_text(json.dumps(rows, indent=2))
print('BASE', float(np.mean(abs(p[dev] - y[dev]))), float(np.mean(abs(p[scope] - y[scope]))))
print('BEST', rows[:3], 'seconds', time.time() - start)
