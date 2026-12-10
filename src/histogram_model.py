"""Portable decoding for the histogram regressor with missing weather values."""
import numpy as np


class HistogramTargetModel:
    def __init__(self, model, power=.5):
        self.model = model
        self.power = power

    def predict(self, frame):
        matrix = frame.replace(-999, np.nan).to_numpy()
        return np.maximum(self.model.predict(matrix), 0) ** (1 / self.power)
