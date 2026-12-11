"""Target-free calendar adjacency and visibility context for the known period."""
from .pipeline import *
from .repaired_weather import repair
from .extended_profiles import extended_matrix, ExtendedCandidate

def build_auxiliary(train, test, weather):
    calendar = pd.concat([train[[DAY, WEEKDAY, HOLIDAY, OPEN]], test[[DAY, WEEKDAY, HOLIDAY, OPEN]]]).groupby(DAY).first().reindex(range(1, 366))
    out = pd.DataFrame(index=calendar.index)
    wd = calendar[WEEKDAY].map(dict(zip(WEEKDAYS, range(7))))
    for key, flag in [('holiday', calendar[HOLIDAY].eq('Да')), ('nonwork', (wd >= 5) | calendar[HOLIDAY].eq('Да')), ('closed', calendar[OPEN].eq('Нет'))]:
        idx = np.arange(len(flag))
        v = flag.to_numpy()
        past = np.maximum.accumulate(np.where(v, idx, -30))
        future = np.minimum.accumulate(np.where(v, idx, len(flag) + 30)[::-1])[::-1]
        out[key + '_since'] = np.minimum(idx - past, 30)
        out[key + '_until'] = np.minimum(future - idx, 30)
        for lag in [-2, -1, 1, 2]:
            out[key + '_shift' + str(lag)] = flag.astype(float).shift(lag).fillna(0)
        out[key + '_past7'] = flag.astype(float).shift(1).rolling(7, min_periods=1).sum().fillna(0)
        out[key + '_next7'] = flag.astype(float)[::-1].shift(1).rolling(7, min_periods=1).sum()[::-1].fillna(0)
    visibility = weather[VIS]
    for stat in ['mean', 'min', 'max', 'std']:
        out['visibility_day_' + stat] = getattr(visibility.groupby(level=0), stat)()
    for lag in [-1, 1, 3]:
        out['visibility_day_shift' + str(lag)] = out.visibility_day_mean.shift(lag)
    out['daylight_hours'] = (weather[SOLAR] > 0).astype(float).groupby(level=0).sum()
    out['wet_hours'] = (weather[RAIN] > 0).astype(float).groupby(level=0).sum()
    hourly = pd.DataFrame(index=weather.index)
    for c in out:
        hourly[c] = weather.index.get_level_values(0).map(out[c])
    for window in [6, 24]:
        hourly['visibility_past' + str(window)] = visibility.shift(1).rolling(window, min_periods=1).mean()
        hourly['visibility_next' + str(window)] = visibility[::-1].shift(1).rolling(window, min_periods=1).mean()[::-1]
    return hourly

def calendar_matrix(frame, context, weather, observed, base, daily, auxiliary):
    fixed = repair(frame, weather)
    x = extended_matrix('histogram', frame, context, weather, observed, base, daily)
    q = fixed[[DAY, HOUR]].merge(auxiliary.reset_index(), on=[DAY, HOUR], how='left').drop(columns=[DAY, HOUR])
    return pd.concat([x.reset_index(drop=True), q.reset_index(drop=True)], axis=1).replace(-999, np.nan)


class CalendarCandidate(ExtendedCandidate):
    def __init__(self, model, context, weather, observed, base, daily, auxiliary):
        super().__init__(model, 'histogram', context, weather, observed, base, daily)
        self.auxiliary = auxiliary

    def predict(self, frame):
        if len(frame) > 256:
            return np.concatenate([self.predict(frame.iloc[i:i+256])
                                   for i in range(0, len(frame), 256)])
        x = calendar_matrix(frame, self.context, self.weather, self.observed,
                            self.normalization, self.daily, self.auxiliary)
        return postprocess(np.maximum(self.model.predict(x.to_numpy()), 0)**2, frame)
