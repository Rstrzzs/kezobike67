"""Select regularized demand-dependent calendar residual corrections."""
import argparse
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor
from .pipeline import *
from .context import context_features
from .hour_bias import load_oof
from .holdout import histogram_holdout
from .demand_bias_model import design, DemandBiasPredictor


def fit_correction(x, y, p, a, indices, valid, alpha):
    tr = np.asarray(indices)
    tr = tr[a.iloc[tr][OPEN].eq('Да').to_numpy() & valid[tr]]
    return QuantileRegressor(quantile=.5, alpha=alpha, fit_intercept=False,
                             solver='highs').fit(x[tr], y[tr]-p[tr])


def search(a, y, p, folds):
    dev = np.asarray(folds['development_indices'])
    results = []
    for grouping in ['work', 'three', 'weekday']:
        for power in [.5, 1, 1.5]:
            x, valid = design(a, p, grouping, power)
            for alpha in [.0015, .002, .0025, .003, .004]:
                q = np.full(len(a), np.nan)
                for fold in folds['folds']:
                    va = np.asarray(fold['valid'])
                    tr = np.setdiff1d(dev, va)
                    model = fit_correction(x, y, p, a, tr, valid, alpha)
                    q[va] = postprocess(p[va]+model.predict(x[va]), a.iloc[va])
                results.append(dict(grouping=grouping, power=power, alpha=alpha,
                    diagnostic_cv_mae=float(np.mean(abs(q[dev]-y[dev]))),
                    fold_mae=[float(np.mean(abs(q[f['valid']]-y[f['valid']]))) for f in folds['folds']]))
    config = min(results, key=lambda row: row['diagnostic_cv_mae'])
    config.update(grid_size=len(results), target_public_mae=71, public_mae=None)
    (ROOT/'configs/demand_bias.json').write_text(json.dumps(config,indent=2))
    print(config,flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--search', action='store_true')
    args = parser.parse_args()
    a = pd.read_csv(ROOT/'data/train.csv')
    test = pd.read_csv(ROOT/'data/test.csv')
    sample = pd.read_csv(ROOT/'data/sample_submission.csv')
    previous = pd.read_csv(ROOT/'reports/predictions.csv')
    folds = json.loads((ROOT/'reports/folds.json').read_text())
    configs = {k: json.loads((ROOT/'configs'/(k+'.json')).read_text()) for k in
               ['refined', 'calibrated', 'power', 'small_trees', 'histogram']}
    y = a[TARGET].to_numpy()
    p = load_oof(a, previous, *configs.values())
    if args.search:
        search(a, y, p, folds)
        return
    config = json.loads((ROOT/'configs/demand_bias.json').read_text())
    dev = np.asarray(folds['development_indices'])
    hold = np.asarray(folds['holdout_indices'])
    x, valid = design(a, p, config['grouping'], config['power'])
    correction = fit_correction(x, y, p, a, dev, valid, config['alpha'])
    base = load_predictor(ROOT/'models/histogram_pipeline.joblib')
    hp = histogram_holdout(a, context_features(a, base.context), y, folds, previous, configs)
    old_score = float(np.mean(abs(hp-y[hold])))
    hx, _ = design(a.iloc[hold], hp, config['grouping'], config['power'])
    q = postprocess(hp+correction.predict(hx), a.iloc[hold])
    score = float(np.mean(abs(q-y[hold])))
    print('Holdout before/after',old_score,score,flush=True)
    predictor = DemandBiasPredictor(base, correction, config['grouping'], config['power'])
    path = ROOT/'models/demand_bias_pipeline.joblib'
    joblib.dump(predictor,path,compress=3)
    submission = make_submission(predictor,test,sample)
    repeated = make_submission(joblib.load(path),test,sample)
    np.testing.assert_allclose(submission[TARGET],repeated[TARGET],rtol=0,atol=1e-8)
    submission.to_csv(ROOT/'submissions/submission_demand_bias.csv',index=False)
    report = dict(config, previous_holdout_mae=old_score,holdout_mae=score,
        previous_hour_bias_holdout_mae=75.89812545815793,
        coefficient_count=len(correction.coef_),nonzero_coefficients=int(np.count_nonzero(correction.coef_)),
        holdout_rows=len(hold),test_rows=len(test),same_previously_published_holdout=True,
        serialization_max_difference=float(abs(submission[TARGET]-repeated[TARGET]).max()))
    (ROOT/'reports/demand_bias_validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
