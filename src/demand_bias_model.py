"""Sparse calendar and demand-level features for robust residual calibration."""
import numpy as np
import pandas as pd
from scipy import sparse
from .pipeline import HOUR, WEEKDAY, WEEKDAYS, HOLIDAY, postprocess


def design(frame, prediction, grouping, power):
    hour = pd.to_numeric(frame[HOUR], errors='coerce').replace([np.inf, -np.inf], np.nan)
    weekday = frame[WEEKDAY].map({name: i for i, name in enumerate(WEEKDAYS)})
    valid = hour.between(0, 23) & hour.mod(1).eq(0) & weekday.notna()
    work = (weekday < 5) & frame[HOLIDAY].eq('Нет')
    if grouping == 'work':
        daytype = work.astype(int)
        count = 2
    elif grouping == 'three':
        daytype = np.where(work, 0, np.where(weekday.eq(5) & frame[HOLIDAY].eq('Нет'), 1, 2))
        count = 3
    else:
        daytype = weekday.fillna(0)
        count = 7
    codes = (hour.where(valid, 0).fillna(0).astype(int)*count+daytype).where(valid, -1).to_numpy().astype(int)
    rows = np.flatnonzero(valid)
    indicator = sparse.csr_matrix((np.ones(len(rows)), (rows, codes[rows])),
                                 shape=(len(frame), 24*count))
    level = (np.maximum(np.nan_to_num(prediction), 0)/1000)**power
    return sparse.hstack([indicator, indicator.multiply(level[:, None])], format='csr'), valid.to_numpy()


class DemandBiasPredictor:
    def __init__(self, base, correction, grouping, power):
        self.base = base
        self.correction = correction
        self.grouping = grouping
        self.power = power

    def predict(self, frame):
        prediction = self.base.predict(frame)
        x, _ = design(frame, prediction, self.grouping, self.power)
        return postprocess(prediction+self.correction.predict(x), frame)
