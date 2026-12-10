"""A small histogram ensemble, compared on the original day groups."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
import argparse
import itertools
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from .pipeline import *
from .context import ContextPredictor, context_features
from .refine import fit_model, predict_model
from .power import fit as fit_power
from .small_trees import fit as fit_small
from .histogram_model import HistogramTargetModel


def fit(leaves, iterations, x, y):
    model = HistGradientBoostingRegressor(loss='squared_error', learning_rate=.05,
        max_iter=iterations, max_leaf_nodes=leaves, min_samples_leaf=15,
        l2_regularization=2, early_stopping=False, random_state=2027)
    model.fit(x.replace(-999, np.nan).to_numpy(), np.sqrt(y))
    return HistogramTargetModel(model)


def search(a, x, y, folds, previous, refined, calibrated, power, small):
    base = refined['base_weight']*previous.oof_prediction.to_numpy()
    for spec in refined['models']:
        path = ROOT/'reports'/('context_refined_' + spec['name'] + '.npz')
        base += spec['weight']*np.load(path)['p']
    base = power['base_weight']*postprocess(calibrated['scale']*base + calibrated['offset'], a)
    for spec in power['models']:
        path = ROOT/'reports'/('context_power_' + spec['kind'] + '_' + str(spec['power']) + '.npz')
        base += spec['weight']*np.load(path)['p']
    base = small['base_weight']*base + small['weight']*np.load(ROOT/'reports/context_small_trees.npz')['p']
    predictions = [base]
    specs = []
    matrix = x.replace(-999, np.nan).to_numpy()
    for leaves in [15, 31]:
        oof = np.full(len(a), np.nan)
        ns = []
        for fold in folds['folds']:
            tr = np.array(fold['train'])
            tr = tr[a.iloc[tr][OPEN].to_numpy() == 'Да']
            va = fold['valid']
            model = HistGradientBoostingRegressor(loss='squared_error', learning_rate=.05,
                max_iter=100, max_leaf_nodes=leaves, min_samples_leaf=15,
                l2_regularization=2, early_stopping=False, random_state=2027, warm_start=True)
            best_score, best_n, best_p = float('inf'), 0, None
            for n in range(100, 4001, 100):
                model.set_params(max_iter=n)
                model.fit(matrix[tr], np.sqrt(y[tr]))
                p = postprocess(np.maximum(model.predict(matrix[va]), 0)**2, a.iloc[va])
                score = float(np.mean(abs(p-y[va])))
                if score < best_score:
                    best_score, best_n, best_p = score, n, p
                if n-best_n >= 500:
                    break
            oof[va] = best_p
            ns.append(best_n)
            print(leaves, best_score, best_n, flush=True)
        np.savez(ROOT/"reports"/("context_histogram_"+str(leaves)+".npz"),p=oof,iterations=ns)
        predictions.append(oof)
        specs.append(dict(leaves=leaves, iterations=int(np.median(ns))))
    dev = folds['development_indices']
    best = (float('inf'), None)
    count = 0
    for combo in itertools.combinations_with_replacement(range(3), 16):
        weights = np.bincount(combo, minlength=3)/16
        p = sum(weight*pred for weight,pred in zip(weights,predictions))
        score = float(np.mean(abs(p[dev]-y[dev])))
        count += 1
        if score < best[0]:
            best = (score, weights)
    score, weights = best
    p = sum(weight*pred for weight,pred in zip(weights,predictions))
    config = dict(base_weight=float(weights[0]),
        models=[dict(spec,weight=float(weight)) for spec,weight in zip(specs,weights[1:]) if weight],
        cv_mae=score, previous_cv_mae=small['cv_mae'],
        fold_mae=[float(np.mean(abs(p[f['valid']]-y[f['valid']]))) for f in folds['folds']],
        grid_size=count, weight_step=.0625, target_public_mae=73, public_mae=None, experimental=True)
    (ROOT/'configs/histogram.json').write_text(json.dumps(config,indent=2))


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
    small = json.loads((ROOT/'configs/small_trees.json').read_text())
    config = json.loads((ROOT/'configs/histogram.json').read_text())
    base = load_predictor(ROOT/'models/small_trees_pipeline.joblib')
    context = base.context
    x = context_features(a, context)
    y = a[TARGET].to_numpy()
    if args.search:
        search(a, x, y, folds, previous, refined, calibrated, power, small)
        return
    dev = np.array(folds['development_indices'])
    dev = dev[a.iloc[dev][OPEN].to_numpy() == 'Да']
    hold = folds['holdout_indices']
    hp = refined['base_weight']*previous.holdout_prediction.iloc[hold].to_numpy()
    for spec in refined['models']:
        model, _ = fit_model(spec['name'], spec['iterations'], x.iloc[dev], y[dev])
        hp += spec['weight']*predict_model(model, spec['name'], x.iloc[hold], a.iloc[hold])
        print('Validated base', spec['name'], flush=True)
    hp = power['base_weight']*postprocess(calibrated['scale']*hp + calibrated['offset'], a.iloc[hold])
    for spec in power['models']:
        model, _ = fit_power(spec, x.iloc[dev], y[dev])
        hp += spec['weight']*postprocess(model.predict(x.iloc[hold]), a.iloc[hold])
    model, _ = fit_small(small['iterations'], x.iloc[dev], y[dev])
    hp = small['base_weight']*hp + small['weight']*postprocess(model.predict(x.iloc[hold]), a.iloc[hold])
    old_score = float(np.mean(abs(hp-y[hold])))
    expected = json.loads((ROOT/'reports/small_trees_validation.json').read_text())['holdout_mae']
    np.testing.assert_allclose(old_score, expected, rtol=0, atol=1e-8)
    result = config['base_weight']*hp
    for spec in config['models']:
        model = fit(spec['leaves'], spec['iterations'], x.iloc[dev], y[dev])
        result += spec['weight']*postprocess(model.predict(x.iloc[hold]), a.iloc[hold])
    score = float(np.mean(abs(result-y[hold])))
    print('Holdout before/after', old_score, score, flush=True)
    full = np.flatnonzero(a[OPEN].to_numpy() == 'Да')
    models = [fit(s['leaves'], s['iterations'], x.iloc[full], y[full]) for s in config['models']]
    predictor = ContextPredictor(models, [s['weight'] for s in config['models']],
                                 context, base, config['base_weight'])
    path = ROOT/'models/histogram_pipeline.joblib'
    joblib.dump(predictor, path, compress=3)
    submission = make_submission(predictor, test, sample)
    repeated = make_submission(joblib.load(path), test, sample)
    np.testing.assert_allclose(submission[TARGET], repeated[TARGET], rtol=0, atol=1e-8)
    submission.to_csv(ROOT/'submissions/submission_histogram.csv', index=False)
    report = dict(config, previous_holdout_mae=old_score, holdout_mae=score,
        holdout_rows=len(hold), test_rows=len(test), same_previously_published_holdout=True,
        serialization_max_difference=float(abs(submission[TARGET]-repeated[TARGET]).max()))
    (ROOT/'reports/histogram_validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
