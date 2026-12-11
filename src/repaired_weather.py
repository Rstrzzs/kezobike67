"""Target-free weather repair used only by the clean-data candidates."""
from .pipeline import *
from .context import context_features

WEATHER = [TEMP, HUM, WIND, VIS, DEW, SOLAR, RAIN, SNOW]
SCALES = np.array([20, 50, 5, 1000, 20, 2, 5, 5])


def build_reference(train, test):
    z = features(pd.concat([train[RAW], test[RAW]], ignore_index=True), 'clean').replace(-999, np.nan)
    observed = z[z[HOUR].notna()].groupby([DAY, HOUR])[WEATHER].median()
    grid = pd.MultiIndex.from_product([range(1, 366), range(24)], names=[DAY, HOUR])
    return observed.reindex(grid).interpolate(limit_direction='both')


def repair(frame, reference):
    out = frame.copy().reset_index(drop=True)
    z = features(frame, 'clean').replace(-999, np.nan).reset_index(drop=True)
    for i in np.flatnonzero(z[HOUR].isna()):
        if pd.isna(z.loc[i, DAY]):
            continue
        candidates = reference.loc[z.loc[i, DAY]]
        available = np.isfinite(z.loc[i, WEATHER].to_numpy(dtype=float))
        if available.sum() < 4:
            continue
        delta = (candidates.to_numpy()[:, available] - z.loc[i, WEATHER].to_numpy(dtype=float)[available]) / SCALES[available]
        distance = np.mean(delta**2, axis=1)
        matches = np.flatnonzero(distance < 1e-12)
        if len(matches) == 1:
            out.loc[i, HOUR] = candidates.index[matches[0]]
    q = out[[DAY, HOUR]].merge(reference.reset_index(), on=[DAY, HOUR], how='left')
    # Collapse duplicate measurements to their covariate-only hourly reference.
    for col in WEATHER:
        out[col] = q[col].where(q[col].notna(), z[col])
    out[KELVIN] = out[TEMP] + 273.15
    out[KMH] = out[WIND] * 3.6
    return out


def matrix(frame, reference, context):
    return context_features(repair(frame, reference), context)
