"""Calendar groups and a portable regularized residual-offset predictor."""
import numpy as np
import pandas as pd
from .pipeline import HOUR, WEEKDAY, WEEKDAYS, HOLIDAY, SEASON, OPEN, postprocess


def group_keys(frame, mode):
    hour = pd.to_numeric(frame[HOUR], errors='coerce').replace([np.inf, -np.inf], np.nan)
    valid = hour.between(0, 23) & hour.mod(1).eq(0)
    h = hour.fillna(-1).astype(int).astype(str)
    work = frame[WEEKDAY].isin(WEEKDAYS[:5]) & frame[HOLIDAY].eq('Нет')
    if mode == 'hour':
        keys = h
    elif mode == 'hour_work':
        keys = h + '_' + work.astype(str)
    else:
        period = pd.Series(np.digitize(hour.fillna(-1), [7, 10, 17, 21]), index=frame.index).astype(str)
        keys = frame[SEASON] + '_' + period
        if mode == 'season_hour_work':
            keys += '_' + work.astype(str)
    return keys.where(valid, 'unknown')


def fit_offsets(frame, target, prediction, mode, prior):
    keys = group_keys(frame, mode)
    eligible = frame[OPEN].eq('Да') & keys.ne('unknown')
    values = pd.DataFrame({'key': keys.to_numpy(), 'residual': np.asarray(target)-prediction})
    stats = values.loc[eligible.to_numpy()].groupby('key').residual.agg(['median', 'count'])
    return (stats['median']*stats['count']/(stats['count']+prior)).to_dict()


class HourBiasPredictor:
    def __init__(self, base, mode, offsets):
        self.base = base
        self.mode = mode
        self.offsets = offsets

    def predict(self, frame):
        shift = group_keys(frame, self.mode).map(self.offsets).fillna(0).to_numpy()
        return postprocess(self.base.predict(frame)+shift, frame)
