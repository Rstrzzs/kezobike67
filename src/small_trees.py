"""Evaluate and refit the smaller-tree specialist on the original day folds."""
import argparse
import json
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from .pipeline import *
from .context import ContextPredictor, context_features
from .target_models import PowerTargetRegressor, root_mae
from .refine import fit_model, predict_model
from .power import fit as fit_power


def fit(iterations, x, y, valid=None, yvalid=None, open_mask=None):
    model = LGBMRegressor(n_estimators=iterations, num_leaves=15,
        min_child_samples=15, learning_rate=.03, objective='regression_l1',
        metric='None', reg_lambda=3, n_jobs=4, verbosity=-1,
        random_state=2027, extra_trees=True)
    kwargs = {}
    if valid is not None:
        kwargs = dict(eval_set=[(valid.to_numpy(), np.sqrt(yvalid))],
            eval_sample_weight=[open_mask], eval_metric=root_mae,
            callbacks=[early_stopping(600, first_metric_only=True, verbose=False), log_evaluation(0)])
    model.fit(x.to_numpy(), np.sqrt(y), **kwargs)
    n = model.best_iteration_ if valid is not None else iterations
    return PowerTargetRegressor(model, .5), int(n)


def search(a, x, y, folds, previous, refined, calibrated, power):
    p = refined['base_weight'] * previous.oof_prediction.to_numpy()
    for spec in refined['models']:
        path = ROOT / 'reports' / ('context_refined_' + spec['name'] + '.npz')
        p += spec['weight'] * np.load(path)['p']
    p = power['base_weight'] * postprocess(calibrated['scale'] * p + calibrated['offset'], a)
    for spec in power['models']:
        path = ROOT / 'reports' / ('context_power_' + spec['kind'] + '_' + str(spec['power']) + '.npz')
        p += spec['weight'] * np.load(path)['p']
    specialist = np.full(len(a), np.nan)
    ns = []
    for fold in folds['folds']:
        tr = np.array(fold['train'])
        tr = tr[a.iloc[tr][OPEN].to_numpy() == 'Да']
        va = fold['valid']
        model, n = fit(20000, x.iloc[tr], y[tr], x.iloc[va], y[va],
                       (a.iloc[va][OPEN] == 'Да').astype(float))
        specialist[va] = postprocess(model.predict(x.iloc[va]), a.iloc[va])
        ns.append(n)
        print(float(np.mean(abs(specialist[va] - y[va]))), n, flush=True)
    np.savez(ROOT / 'reports/context_small_trees.npz', p=specialist, iterations=ns)
    dev = folds['development_indices']
    candidates = []
    for weight in np.arange(0, 1.001, .125):
        q = (1-weight)*p + weight*specialist
        candidates.append((float(np.mean(abs(q[dev]-y[dev]))), float(weight)))
    score, weight = min(candidates)
    q = (1-weight)*p + weight*specialist
    config = dict(base_weight=1-weight, weight=weight, num_leaves=15,
        min_child_samples=15, iterations=int(np.median(ns)), maximum=20000,
        learning_rate=.03, reg_lambda=3, random_state=2027,
        cv_mae=score, previous_cv_mae=power['cv_mae'],
        fold_mae=[float(np.mean(abs(q[f['valid']]-y[f['valid']]))) for f in folds['folds']],
        grid_size=len(candidates), weight_step=.125, previous_public_mae=75.32567,
        target_public_mae=71, public_mae=None)
    (ROOT/'configs/small_trees.json').write_text(json.dumps(config,indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--search', action='store_true')
    args = parser.parse_args()
    a = pd.read_csv(ROOT/'data/train.csv')
    test = pd.read_csv(ROOT/'data/test.csv')
    sample = pd.read_csv(ROOT/'data/sample_submission.csv')
    folds = json.loads((ROOT/'reports/folds.json').read_text())
    previous = pd.read_csv(ROOT/'reports/predictions.csv')
    refined = json.loads((ROOT/'configs/refined.json').read_text())
    calibrated = json.loads((ROOT/'configs/calibrated.json').read_text())
    power = json.loads((ROOT/'configs/power.json').read_text())
    base = load_predictor(ROOT/'models/power_pipeline.joblib')
    context = base.context
    x = context_features(a, context)
    y = a[TARGET].to_numpy()
    if args.search:
        search(a, x, y, folds, previous, refined, calibrated, power)
        return
    config = json.loads((ROOT/'configs/small_trees.json').read_text())
    dev = np.array(folds['development_indices'])
    dev = dev[a.iloc[dev][OPEN].to_numpy() == 'Да']
    hold = folds['holdout_indices']
    hp = refined['base_weight'] * previous.holdout_prediction.iloc[hold].to_numpy()
    for spec in refined['models']:
        model, _ = fit_model(spec['name'], spec['iterations'], x.iloc[dev], y[dev])
        hp += spec['weight'] * predict_model(model, spec['name'], x.iloc[hold], a.iloc[hold])
        print('Validated base', spec['name'], flush=True)
    hp = power['base_weight'] * postprocess(calibrated['scale']*hp + calibrated['offset'], a.iloc[hold])
    for spec in power['models']:
        model, _ = fit_power(spec, x.iloc[dev], y[dev])
        hp += spec['weight'] * postprocess(model.predict(x.iloc[hold]), a.iloc[hold])
    old_score = float(np.mean(abs(hp-y[hold])))
    expected = json.loads((ROOT/'reports/power_validation.json').read_text())['holdout_mae']
    np.testing.assert_allclose(old_score, expected, rtol=0, atol=1e-8)
    model, _ = fit(config['iterations'], x.iloc[dev], y[dev])
    result = config['base_weight']*hp + config['weight']*postprocess(model.predict(x.iloc[hold]), a.iloc[hold])
    score = float(np.mean(abs(result-y[hold])))
    print('Holdout before/after', old_score, score, flush=True)
    full = np.flatnonzero(a[OPEN].to_numpy() == 'Да')
    model, _ = fit(config['iterations'], x.iloc[full], y[full])
    predictor = ContextPredictor([model], [config['weight']], context, base, config['base_weight'])
    path = ROOT/'models/small_trees_pipeline.joblib'
    joblib.dump(predictor, path, compress=3)
    submission = make_submission(predictor, test, sample)
    repeated = make_submission(joblib.load(path), test, sample)
    np.testing.assert_allclose(submission[TARGET], repeated[TARGET], rtol=0, atol=1e-8)
    submission.to_csv(ROOT/'submissions/submission_small_trees.csv', index=False)
    report = dict(config, previous_holdout_mae=old_score, holdout_mae=score,
        holdout_rows=len(hold), test_rows=len(test), same_previously_published_holdout=True,
        serialization_max_difference=float(abs(submission[TARGET]-repeated[TARGET]).max()))
    (ROOT/'reports/small_trees_validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
