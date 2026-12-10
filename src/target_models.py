"""Portable decoding and original-scale metrics for power-transformed targets."""
import numpy as np


class PowerTargetRegressor:
    def __init__(self, model, power):
        self.model = model
        self.power = power

    def predict(self, frame):
        matrix = frame.to_numpy() if hasattr(self.model, 'booster_') else frame
        return np.maximum(self.model.predict(matrix), 0) ** (1 / self.power)


class RawPowerMAE:
    def __init__(self, power):
        self.power = power

    def is_max_optimal(self):
        return False

    def get_final_error(self, error, weight):
        return error / (weight + 1e-38)

    def evaluate(self, approxes, target, weight):
        errors = abs(np.maximum(np.asarray(approxes[0]), 0) ** (1 / self.power)
                     - np.maximum(np.asarray(target), 0) ** (1 / self.power))
        if weight is None:
            return float(errors.sum()), len(errors)
        return float((errors * np.asarray(weight)).sum()), float(np.sum(weight))


def root_mae(target, prediction, weight):
    errors = abs(np.maximum(prediction, 0) ** 2 - np.maximum(target, 0) ** 2)
    if weight is None:
        return 'raw_mae', float(np.mean(errors)), False
    return 'raw_mae', float(np.sum(errors * weight) / np.sum(weight)), False
