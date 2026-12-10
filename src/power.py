"""Search and refit power-target models with original-scale early stopping."""
import argparse
import itertools
import json
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from .pipeline import *
from .context import context_features, ContextPredictor
from .refine import fit_model, predict_model
from .target_models import PowerTargetRegressor, RawPowerMAE, root_mae


def fit(spec, x, y, valid=None, yvalid=None, open_mask=None):
    if spec['kind'] == 'cat':
        model = CatBoostRegressor(iterations=spec['iterations'], depth=6, learning_rate=.04,
            loss_function='MAE', eval_metric=RawPowerMAE(spec['power']), l2_leaf_reg=4,
            random_seed=2027, thread_count=4, verbose=False, allow_writing_files=False)
        kwargs = {}
        if valid is not None:
            kwargs = dict(eval_set=Pool(valid, yvalid ** spec['power'], weight=open_mask),
                          early_stopping_rounds=500)
        model.fit(x, y ** spec['power'], **kwargs)
        n = model.tree_count_
    else:
        model = LGBMRegressor(n_estimators=spec['iterations'], num_leaves=31,
            min_child_samples=8, learning_rate=.035, objective='regression_l1',
            metric='None', reg_lambda=2, n_jobs=4, verbosity=-1, random_state=2027,
            extra_trees=True)
        kwargs = {}
        if valid is not None:
            kwargs = dict(eval_set=[(valid.to_numpy(), np.sqrt(yvalid))],
                eval_sample_weight=[open_mask], eval_metric=root_mae,
                callbacks=[early_stopping(600, first_metric_only=True, verbose=False), log_evaluation(0)])
        model.fit(x.to_numpy(), np.sqrt(y), **kwargs)
        n = model.best_iteration_ if valid is not None else spec['iterations']
    return PowerTargetRegressor(model, spec['power']), int(n)


def search(a, x, y, folds, previous, refined, calibrated):
    base = refined['base_weight'] * previous.oof_prediction.to_numpy()
    for spec in refined['models']:
        p = ROOT / 'reports' / ('context_refined_' + spec['name'] + '.npz')
        base += spec['weight'] * np.load(p)['p']
    base = postprocess(calibrated['scale'] * base + calibrated['offset'], a)
    predictions = [base]
    specs = []
    for kind, power in [('cat', .35), ('lgb', .5)]:
        spec = dict(kind=kind, power=power, iterations=8500 if kind == 'cat' else 9000)
        p = np.full(len(a), np.nan)
        ns = []
        for fold in folds['folds']:
            tr = np.array(fold['train'])
            tr = tr[a.iloc[tr][OPEN].to_numpy() == 'Да']
            va = fold['valid']
            model, n = fit(spec, x.iloc[tr], y[tr], x.iloc[va], y[va],
                           (a.iloc[va][OPEN] == 'Да').astype(float))
            p[va] = postprocess(model.predict(x.iloc[va]), a.iloc[va])
            ns.append(n)
            print(kind, power, float(np.mean(abs(p[va] - y[va]))), n, flush=True)
        np.savez(ROOT / "reports" / ("context_power_" + kind + "_" + str(power) + ".npz"), p=p, iterations=ns)
        predictions.append(p)
        specs.append(dict(kind=kind, power=power, iterations=int(np.median(ns))))
    dev = folds['development_indices']
    best = (float('inf'), None)
    count = 0
    for combo in itertools.combinations_with_replacement(range(3), 8):
        weights = np.bincount(combo, minlength=3) / 8
        p = sum(weight * pred for weight, pred in zip(weights, predictions))
        score = float(np.mean(abs(p[dev] - y[dev])))
        count += 1
        if score < best[0]:
            best = (score, weights)
    score, weights = best
    p = sum(weight * pred for weight, pred in zip(weights, predictions))
    config = dict(base_weight=float(weights[0]),
        models=[dict(spec, weight=float(weight)) for spec, weight in zip(specs, weights[1:]) if weight],
        cv_mae=score, previous_cv_mae=calibrated['cv_mae'],
        fold_mae=[float(np.mean(abs(p[f['valid']] - y[f['valid']]))) for f in folds['folds']],
        grid_size=count, weight_step=.125, previous_public_mae=75.61129,
        target_public_mae=74, public_mae=None)
    (ROOT / 'configs/power.json').write_text(json.dumps(config, indent=2))
    print(config, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--search', action='store_true')
    args = parser.parse_args()
    a = pd.read_csv(ROOT / 'data/train.csv')
    test = pd.read_csv(ROOT / 'data/test.csv')
    sample = pd.read_csv(ROOT / 'data/sample_submission.csv')
    folds = json.loads((ROOT / 'reports/folds.json').read_text())
    previous = pd.read_csv(ROOT / 'reports/predictions.csv')
    refined = json.loads((ROOT / 'configs/refined.json').read_text())
    calibrated = json.loads((ROOT / 'configs/calibrated.json').read_text())
    y = a[TARGET].to_numpy()
    base = load_predictor(ROOT / 'models/calibrated_pipeline.joblib')
    context = base.base.context
    x = context_features(a, context)
    if args.search:
        search(a, x, y, folds, previous, refined, calibrated)
        return
    config = json.loads((ROOT / 'configs/power.json').read_text())
    dev = np.array(folds['development_indices'])
    dev = dev[a.iloc[dev][OPEN].to_numpy() == 'Да']
    hold = folds['holdout_indices']
    hp = refined['base_weight'] * previous.holdout_prediction.iloc[hold].to_numpy()
    for spec in refined['models']:
        model, _ = fit_model(spec['name'], spec['iterations'], x.iloc[dev], y[dev])
        hp += spec['weight'] * predict_model(model, spec['name'], x.iloc[hold], a.iloc[hold])
        print('Validated base', spec['name'], flush=True)
    hp = postprocess(calibrated['scale'] * hp + calibrated['offset'], a.iloc[hold])
    old_score = float(np.mean(abs(hp - y[hold])))
    expected = json.loads((ROOT / 'reports/calibrated_validation.json').read_text())['holdout_mae']
    np.testing.assert_allclose(old_score, expected, rtol=0, atol=1e-8)
    result = config['base_weight'] * hp
    for spec in config['models']:
        model, _ = fit(spec, x.iloc[dev], y[dev])
        result += spec['weight'] * postprocess(model.predict(x.iloc[hold]), a.iloc[hold])
    score = float(np.mean(abs(result - y[hold])))
    print('Holdout before/after', old_score, score, flush=True)
    models = []
    full = np.flatnonzero(a[OPEN].to_numpy() == 'Да')
    for spec in config['models']:
        model, _ = fit(spec, x.iloc[full], y[full])
        models.append(model)
    predictor = ContextPredictor(models, [s['weight'] for s in config['models']],
                                 context, base, config['base_weight'])
    path = ROOT / 'models/power_pipeline.joblib'
    joblib.dump(predictor, path, compress=3)
    submission = make_submission(predictor, test, sample)
    repeated = make_submission(joblib.load(path), test, sample)
    np.testing.assert_allclose(submission[TARGET], repeated[TARGET], rtol=0, atol=1e-8)
    submission.to_csv(ROOT / 'submissions/submission_power.csv', index=False)
    report = dict(config, previous_holdout_mae=old_score, holdout_mae=score,
        holdout_rows=len(hold), test_rows=len(test), same_previously_published_holdout=True,
        serialization_max_difference=float(abs(submission[TARGET] - repeated[TARGET]).max()))
    (ROOT / 'reports/power_validation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
