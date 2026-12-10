"""Spline demand baseline and a CatBoost residual model; fitted on training rows only."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from catboost import CatBoostRegressor
from .pipeline import HOUR, DAY, TEMP, HUM, RAIN, SNOW, WIND, SOLAR


class SmoothDemand:
    def design(self, x, fit=False):
        x = x.replace(-999, np.nan)
        if fit:
            self.imputer = SimpleImputer(strategy='median')
            self.splines = {}
        values = self.imputer.fit_transform(x) if fit else self.imputer.transform(x)
        z = pd.DataFrame(values, columns=x.columns)
        mats = {}
        for c, knots in [(HOUR,12),(DAY,9),(TEMP,7),(HUM,5),(RAIN,4),(SNOW,4),(WIND,4),(SOLAR,5)]:
            if fit:
                self.splines[c] = SplineTransformer(n_knots=knots, degree=3)
            mats[c] = self.splines[c].fit_transform(z[[c]]) if fit else self.splines[c].transform(z[[c]])
        h, d, t = mats[HOUR], mats[DAY], mats[TEMP]
        work = z.workday.to_numpy()[:,None]
        rain = (z[RAIN].to_numpy()>0)[:,None]
        blocks = [np.ones((len(x),1)), *mats.values(), work, rain]
        for v in [h, np.einsum('ij,ik->ijk',h,d).reshape(len(x),-1), np.einsum('ij,ik->ijk',h,t).reshape(len(x),-1)]:
            blocks.extend([v, v*work])
        for c in [HUM,RAIN,SNOW,SOLAR]:
            blocks.append(np.einsum('ij,ik->ijk',h,mats[c]).reshape(len(x),-1))
        blocks.extend([h*rain, d*rain, t*rain])
        return np.concatenate(blocks, axis=1)

    def fit(self, x, y):
        self.model = Ridge(alpha=.5).fit(self.design(x, True), np.log1p(y))
        return self

    def predict(self, x):
        # Bound spline-matrix memory for CSV requests, independent of batch size.
        if len(x) > 1024:
            return np.concatenate([self.predict(x.iloc[i:i+1024]) for i in range(0,len(x),1024)])
        return np.maximum(np.expm1(self.model.predict(self.design(x))), 0)


class SmoothResidual:
    def __init__(self, iterations=7000, thread_count=2):
        self.base = SmoothDemand()
        self.booster = CatBoostRegressor(iterations=iterations, depth=6, loss_function='MAE', learning_rate=.03,
            l2_leaf_reg=5, random_seed=2026, thread_count=thread_count, verbose=False, allow_writing_files=False)

    def fit(self, x, y, valid=None, yvalid=None):
        self.base.fit(x, y)
        baseline = self.base.predict(x)
        augmented = x.assign(smooth_base=baseline)
        kwargs = {}
        if valid is not None:
            baseline_valid = self.base.predict(valid)
            kwargs = {'eval_set': (valid.assign(smooth_base=baseline_valid), np.asarray(yvalid)-baseline_valid),
                      'early_stopping_rounds':400}
        self.booster.fit(augmented, np.asarray(y)-baseline, **kwargs)
        self.tree_count_ = self.booster.tree_count_
        return self

    def predict(self, x):
        baseline = self.base.predict(x)
        return baseline + self.booster.predict(x.assign(smooth_base=baseline))
