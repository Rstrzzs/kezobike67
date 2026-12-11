"""Portable inference for clean weather and observed training-day demand models."""
import numpy as np
import pandas as pd
from .pipeline import HOUR, WEEKDAY, HOLIDAY, postprocess
from .context import context_features
from .repaired_weather import repair
from .demand_neighbors import neighbor_features


def category_features(frame, context):
    x = context_features(frame, context)
    weekday = x[WEEKDAY]
    daytype = np.where((weekday < 5) & (x[HOLIDAY] == 0), 0,
                       np.where((weekday == 5) & (x[HOLIDAY] == 0), 1, 2))
    x['hour_three_type'] = x[HOUR] + 24 * daytype
    return x


def feature_matrix(kind, frame, context, weather, observed=None):
    if kind == 'category':
        return category_features(frame, context)
    fixed = repair(frame, weather)
    x = context_features(fixed, context)
    if kind == 'neighbor':
        x = pd.concat([x.reset_index(drop=True), neighbor_features(fixed, observed)], axis=1)
    elif kind != 'clean':
        raise ValueError('Unknown profile model: ' + kind)
    return x


class ProfileCandidate:
    def __init__(self, model, kind, context, weather, observed=None):
        self.model = model
        self.kind = kind
        self.context = context
        self.weather = weather
        self.observed = observed

    def predict(self, frame):
        # Bound nearest-reference matrices for large CSV requests.
        if len(frame) > 256:
            return np.concatenate([self.predict(frame.iloc[i:i+256])
                                   for i in range(0, len(frame), 256)])
        x = feature_matrix(self.kind, frame, self.context, self.weather, self.observed)
        root_prediction = self.model.predict(x.to_numpy())
        return postprocess(np.maximum(root_prediction, 0) ** 2, frame)


class ProfileBlendPredictor:
    def __init__(self, base, models, weights):
        if len(models) != len(weights) or min(weights, default=0) < 0 or sum(weights) > 1:
            raise ValueError('Invalid ensemble weights')
        self.base = base
        self.models = models
        self.weights = weights

    def predict(self, frame):
        prediction = (1 - sum(self.weights)) * self.base.predict(frame)
        for model, weight in zip(self.models, self.weights):
            prediction += weight * model.predict(frame)
        return postprocess(prediction, frame)
