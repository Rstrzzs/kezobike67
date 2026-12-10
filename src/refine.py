"""Reproduce the refined weather ensemble, selected on development day folds."""
import argparse
import itertools
import json
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from .pipeline import *
from .context import build_context, context_features, ContextPredictor
from .smooth import SmoothResidual
from .train_context import build as build_context_model

NAMES = ['context_cat6', 'context_lgb31', 'cat_sqrt', 'smooth_weather', 'lgb_extra', 'lgb_sqrt']


def sqrt_target(name):
    return name in ['cat_sqrt', 'lgb_sqrt']


def build_model(name, iterations):
    if name.startswith('context_'):
        spec = dict(kind='cat' if name == 'context_cat6' else 'lgb',
                    depth=6, num_leaves=31, iterations=iterations)
        return build_context_model(spec)
    if name == 'smooth_weather':
        return SmoothResidual(iterations, 4)
    if name == 'cat_sqrt':
        return CatBoostRegressor(iterations=iterations, depth=6, learning_rate=.04,
            loss_function='MAE', l2_leaf_reg=4, random_seed=2027, thread_count=4,
            verbose=False, allow_writing_files=False)
    return LGBMRegressor(n_estimators=iterations, num_leaves=31, min_child_samples=8,
        learning_rate=.035, objective='regression_l1', reg_lambda=2, n_jobs=4,
        verbosity=-1, random_state=2027, extra_trees=name == 'lgb_extra')


def fit_model(name, iterations, x, y, valid=None, yvalid=None):
    model = build_model(name, iterations)
    target = np.sqrt(y) if sqrt_target(name) else y
    validation_target = np.sqrt(yvalid) if sqrt_target(name) and yvalid is not None else yvalid
    if name == 'smooth_weather':
        model.fit(x, target, valid, validation_target)
        return model, model.tree_count_
    if isinstance(model, LGBMRegressor):
        kwargs = {}
        if valid is not None:
            kwargs = dict(eval_set=[(valid.to_numpy(), validation_target)],
                callbacks=[early_stopping(500 if not name.startswith('context_') else 400, verbose=False),
                           log_evaluation(0)])
        model.fit(x.to_numpy(), target, **kwargs)
        return model, model.best_iteration_ if valid is not None else iterations
    kwargs = {}
    if valid is not None:
        kwargs = dict(eval_set=(valid, validation_target), early_stopping_rounds=400)
    model.fit(x, target, **kwargs)
    return model, model.tree_count_


def predict_model(model, name, x, frame):
    prediction = model.predict(x.to_numpy() if isinstance(model, LGBMRegressor) else x)
    if sqrt_target(name):
        prediction = np.maximum(prediction, 0) ** 2
    return postprocess(prediction, frame)


def search(a, x, y, folds, previous):
    dev = folds['development_indices']
    predictions = [previous.oof_prediction.to_numpy()]
    specs = []
    for name in NAMES:
        oof = np.full(len(a), np.nan)
        iterations = []
        maximum = 6500 if name == 'smooth_weather' else 8000 if name.startswith('lgb') else 7500
        if name.startswith('context_'):
            maximum = 7000 if name == 'context_cat6' else 6000
        for fold in folds['folds']:
            tr = np.array(fold['train'])
            tr = tr[a.iloc[tr][OPEN].to_numpy() == 'Да']
            va = fold['valid']
            model, n = fit_model(name, maximum, x.iloc[tr], y[tr], x.iloc[va], y[va])
            oof[va] = predict_model(model, name, x.iloc[va], a.iloc[va])
            iterations.append(n)
            print(name, float(np.mean(abs(oof[va] - y[va]))), n, flush=True)
        np.savez(ROOT / "reports" / ("context_refined_" + name + ".npz"), p=oof, iterations=iterations)
        predictions.append(oof)
        specs.append(dict(name=name, iterations=int(np.median(iterations))))
    matrix = np.stack(predictions)[:, dev]
    best_score = float('inf')
    grid_size = 0
    for combo in itertools.combinations_with_replacement(range(len(predictions)), 8):
        weights = np.bincount(combo, minlength=len(predictions)) / 8
        score = float(np.mean(abs(weights @ matrix - y[dev])))
        grid_size += 1
        if score < best_score:
            best_score, best_weights = score, weights
    p = sum(weight * pred for weight, pred in zip(best_weights, predictions))
    config = dict(cv_mae=best_score,
        fold_mae=[float(np.mean(abs(p[fold['valid']] - y[fold['valid']]))) for fold in folds['folds']],
        base_weight=float(best_weights[0]),
        models=[dict(spec, weight=float(weight)) for spec, weight in zip(specs, best_weights[1:]) if weight],
        grid_size=grid_size, weight_step=.125, previous_public_mae=76.06804)
    (ROOT / 'configs/refined.json').write_text(json.dumps(config, indent=2))
    print('Frozen selection', config, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--search', action='store_true')
    args = parser.parse_args()
    a = pd.read_csv(ROOT / 'data/train.csv')
    test = pd.read_csv(ROOT / 'data/test.csv')
    sample = pd.read_csv(ROOT / 'data/sample_submission.csv')
    folds = json.loads((ROOT / 'reports/folds.json').read_text())
    previous = pd.read_csv(ROOT / 'reports/predictions.csv')
    y = a[TARGET].to_numpy()
    context = build_context(a, test)
    x = context_features(a, context)
    if args.search:
        search(a, x, y, folds, previous)
        return
    config = json.loads((ROOT / 'configs/refined.json').read_text())
    dev = np.array(folds['development_indices'])
    dev = dev[a.iloc[dev][OPEN].to_numpy() == 'Да']
    hold = folds['holdout_indices']
    holdout_prediction = config['base_weight'] * previous.holdout_prediction.iloc[hold].to_numpy()
    for spec in config['models']:
        model, _ = fit_model(spec['name'], spec['iterations'], x.iloc[dev], y[dev])
        holdout_prediction += spec['weight'] * predict_model(model, spec['name'], x.iloc[hold], a.iloc[hold])
    score = float(np.mean(abs(holdout_prediction - y[hold])))
    print('Frozen holdout MAE', score, flush=True)
    full = np.flatnonzero(a[OPEN].to_numpy() == 'Да')
    models = []
    for spec in config['models']:
        model, _ = fit_model(spec['name'], spec['iterations'], x.iloc[full], y[full])
        models.append(model)
        print('Refitted', spec['name'], flush=True)
    predictor = ContextPredictor(models, [s['weight'] for s in config['models']], context,
        load_predictor(), config['base_weight'], [sqrt_target(s['name']) for s in config['models']])
    path = ROOT / 'models/refined_pipeline.joblib'
    joblib.dump(predictor, path, compress=3)
    submission = make_submission(predictor, test, sample)
    repeated = make_submission(joblib.load(path), test, sample)
    np.testing.assert_allclose(submission[TARGET], repeated[TARGET], atol=1e-8, rtol=0)
    submission.to_csv(ROOT / 'submissions/submission_refined.csv', index=False)
    report = dict(config, public_mae=None, target_public_mae=70, holdout_mae=score, holdout_rows=len(hold), test_rows=len(test),
        known_weather_only=True, same_previously_published_holdout=True,
        serialization_max_difference=float(abs(submission[TARGET]-repeated[TARGET]).max()))
    (ROOT / 'reports/refined_validation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
