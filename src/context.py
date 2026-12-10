"""Weather covariate context across the organizer's known hourly conditions."""
from .pipeline import *

def build_context(frame, test):
    raw = pd.concat([frame[RAW], test[RAW]], ignore_index=True)
    cl = features(raw, 'clean').replace(-999, np.nan)
    z = cl[(cl[HOUR] >= 0) & (cl[HOUR] < 24)].groupby([DAY, HOUR])[[TEMP, HUM, RAIN, SNOW, SOLAR, WIND, DEW]].median()
    z = z.reindex(pd.MultiIndex.from_product([range(1, 366), range(24)], names=[DAY, HOUR])).interpolate(limit_direction='both')
    out = pd.DataFrame(index=z.index)
    for c in z:
        daily = z[c].groupby(level=0)
        for stat in ['mean', 'min', 'max']:
            out[c + 'day_' + stat] = z.index.get_level_values(0).map(getattr(daily, stat)())
        for n in [-3, -1, 1, 3, 6, 24]:
            out[c + 'lag' + str(n)] = z[c].shift(n)
        out[c + 'past6'] = z[c].shift(1).rolling(6, min_periods=1).mean()
        out[c + 'next6'] = z[c][::-1].shift(1).rolling(6, min_periods=1).mean()[::-1]
    return out.fillna(0)

def context_features(frame, ctx):
    x = features(frame, 'demand_v2')
    q = frame[[DAY, HOUR]].merge(ctx.reset_index(), on=[DAY, HOUR], how='left')
    return pd.concat([x.reset_index(drop=True), q.drop(columns=[DAY, HOUR]).reset_index(drop=True)], axis=1).fillna(-999)

class ContextPredictor:

    def __init__(self, models, weights, context, base, base_weight, target_transforms=None):
        self.models = models
        self.weights = weights
        self.context = context
        self.base = base
        self.base_weight = base_weight
        self.target_transforms = target_transforms or [False] * len(models)

    def predict(self, frame):
        x = context_features(frame, self.context)
        result = self.base_weight * self.base.predict(frame)
        transforms = getattr(self, "target_transforms", [False] * len(self.models))
        for model, weight, sqrt_target in zip(self.models, self.weights, transforms):
            prediction = model.predict(x.to_numpy() if hasattr(model, "booster_") else x)
            if sqrt_target:
                prediction = np.maximum(prediction, 0) ** 2
            result += weight * postprocess(prediction, frame)
        return postprocess(result, frame)
