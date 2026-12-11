"""Nearest observed demand profiles, restricted to the fitting fold's days."""
from .pipeline import (
    np, pd, DAY, HOUR, TARGET, TEMP, HUM, RAIN, WIND, SOLAR, SNOW,
    WEEKDAY, WEEKDAYS, HOLIDAY, OPEN,
)
from .repaired_weather import repair


def reference(frame, weather_reference):
    z = repair(frame, weather_reference)
    z = z[z[OPEN].eq('Да') & z[HOUR].between(0, 23)]
    if z.empty:
        raise ValueError('No observed open days for the demand reference')
    columns = [TARGET, TEMP, HUM, RAIN, WIND, SOLAR, SNOW]
    numeric = z.groupby([DAY, HOUR])[columns].median().reset_index()
    calendar = z.groupby(DAY)[[WEEKDAY, HOLIDAY]].first()
    return numeric.merge(calendar, on=DAY, how='left')


def daytype(frame):
    weekday = frame[WEEKDAY].map(dict(zip(WEEKDAYS, range(7))))
    return np.where((weekday < 5) & frame[HOLIDAY].eq('Нет'), 0,
                    np.where(weekday.eq(5) & frame[HOLIDAY].eq('Нет'), 1, 2))


def neighbor_features(frame, ref):
    """Use strictly earlier/later source days; never encode the query day's target."""
    columns = [TARGET, TEMP, HUM, RAIN, WIND, SOLAR, SNOW]
    query_day = frame[DAY].to_numpy(dtype=float)
    query_hour = frame[HOUR].to_numpy(dtype=float)
    query_type, reference_type = daytype(frame), daytype(ref)
    out = {}
    for grouping in ['any', 'type', 'weekday']:
        match = query_hour[:, None] == ref[HOUR].to_numpy()
        if grouping == 'type':
            match &= query_type[:, None] == reference_type
        if grouping == 'weekday':
            match &= frame[WEEKDAY].to_numpy()[:, None] == ref[WEEKDAY].to_numpy()
        delta = ref[DAY].to_numpy()[None, :] - query_day[:, None]
        for direction in [-1, 1]:
            distance = np.where(match & (delta*direction > 0), abs(delta), np.inf)
            closest = distance.argmin(axis=1)
            days_away = distance[np.arange(len(frame)), closest]
            missing = days_away > 28
            prefix = f'neighbor_{grouping}_{direction}_'
            out[prefix+'days'] = np.where(missing, 35, days_away)
            values = ref[columns].iloc[closest].to_numpy(dtype=float)
            values[:, 0] = np.sqrt(values[:, 0])
            values[missing] = np.nan
            for j, column in enumerate(columns):
                out[prefix+column] = values[:, j]
    return pd.DataFrame(out).fillna(-999)
