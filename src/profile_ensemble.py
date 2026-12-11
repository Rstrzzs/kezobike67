"""Select an optional profile ensemble on development days, then verify the old holdout."""
import argparse
import itertools
import hashlib
import importlib.metadata
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from .pipeline import *
from .context import build_context, context_features
from .repaired_weather import build_reference, repair
from .demand_neighbors import reference
from .profile_models import ProfileCandidate, ProfileBlendPredictor, feature_matrix
from .target_models import root_mae
from .hour_bias import load_oof
from .demand_bias import fit_correction
from .demand_bias_model import design

KINDS = ['clean', 'neighbor', 'category']
MAXIMUM = {'clean': 18000, 'neighbor': 16000, 'category': 14000}


def cache_key():
    digest = hashlib.sha256()
    for name in ['data/train.csv', 'data/test.csv', 'reports/folds.json', 'requirements.txt',
                 'src/pipeline.py', 'src/context.py', 'src/target_models.py',
                 'src/repaired_weather.py', 'src/demand_neighbors.py',
                 'src/profile_models.py', 'src/profile_ensemble.py',
                 'src/demand_bias.py', 'src/demand_bias_model.py', 'src/hour_bias.py',
                 'configs/demand_bias.json', 'reports/demand_bias_validation.json',
                 'models/demand_bias_pipeline.joblib']:
        digest.update(name.encode())
        digest.update((ROOT/name).read_bytes())
    for package in ['numpy', 'pandas', 'scikit-learn', 'catboost', 'lightgbm']:
        digest.update(importlib.metadata.version(package).encode())
    return digest.hexdigest()


def read_candidate(kind, a, folds):
    with np.load(ROOT/f'reports/context_profile_{kind}.npz', allow_pickle=False) as saved:
        assert str(saved['fingerprint']) == cache_key(), 'Stale OOF cache; rerun --search'
        p, iterations = saved['p'], saved['iterations']
    assert p.shape == (len(a),)
    assert len(iterations) == len(folds['folds'])
    assert np.isfinite(p[folds['development_indices']]).all()
    return p, iterations


def fit_candidate(kind, iterations, a, y, tr, context, weather, va=None):
    tr = np.asarray(tr)
    tr = tr[a.iloc[tr][OPEN].eq('Да').to_numpy()]
    observed = reference(a.iloc[tr], weather) if kind == 'neighbor' else None
    if va is not None and observed is not None:
        assert not set(observed[DAY]) & set(a.iloc[va][DAY])
    x = feature_matrix(kind, a.iloc[tr], context, weather, observed)
    model = LGBMRegressor(n_estimators=iterations,
        num_leaves=31 if kind == 'category' else 15,
        min_child_samples=8 if kind == 'category' else 15,
        learning_rate=.03, objective='regression_l1', metric='None', reg_lambda=3,
        extra_trees=True, n_jobs=2, verbosity=-1, random_state=2027,
        **dict(min_data_per_group=5, cat_smooth=10, max_cat_threshold=64)
        if kind == 'category' else {})
    kwargs = {}
    if kind == 'category':
        kwargs['categorical_feature'] = [list(x).index(c) for c in
            [HOUR, WEEKDAY, 'hour_workday', 'hour_weekday', 'hour_season', 'hour_three_type']]
    else:
        fixed = repair(a.iloc[tr], weather)
        kwargs['sample_weight'] = 1 / fixed.groupby([DAY, HOUR])[DAY].transform('size').to_numpy()
    if va is not None:
        valid = feature_matrix(kind, a.iloc[va], context, weather, observed)
        kwargs.update(eval_set=[(valid.to_numpy(), np.sqrt(y[va]))],
            eval_sample_weight=[a.iloc[va][OPEN].eq('Да').astype(float)],
            eval_metric=root_mae, callbacks=[early_stopping(
                700 if kind == 'category' else 800, first_metric_only=True, verbose=False),
                log_evaluation(0)])
    model.fit(x.to_numpy(), np.sqrt(y[tr]), **kwargs)
    return ProfileCandidate(model, kind, context, weather, observed), (
        model.best_iteration_ if va is not None else iterations)


def parent_data(a, y, folds):
    previous = pd.read_csv(ROOT/'reports/predictions.csv')
    configs = {k: json.loads((ROOT/'configs'/f'{k}.json').read_text())
               for k in ['refined', 'calibrated', 'power', 'small_trees', 'histogram']}
    hp = load_oof(a, previous, *configs.values())
    bias = json.loads((ROOT/'configs/demand_bias.json').read_text())
    x, valid = design(a, hp, bias['grouping'], bias['power'])
    dev = np.asarray(folds['development_indices'])
    prediction = np.full(len(a), np.nan)
    for fold in folds['folds']:
        va = np.asarray(fold['valid'])
        correction = fit_correction(x, y, hp, a, np.setdiff1d(dev, va), valid, bias['alpha'])
        prediction[va] = postprocess(hp[va] + correction.predict(x[va]), a.iloc[va])
    return hp, prediction, bias, previous, configs


def select(a, y, folds, parent):
    dev = np.asarray(folds['development_indices'])
    # Test has no corrupt hours. Prevent nine repairable validation hours from
    # deciding the blend; also report MAE on every development observation.
    scope = dev[a.iloc[dev][HOUR].between(0, 23).to_numpy()]
    cached = [read_candidate(kind, a, folds) for kind in KINDS]
    candidates = [c[0] for c in cached]
    results = []
    for weights in itertools.product([0, .125, .25, .375], [0, .125, .25], [0, .125, .25]):
        if sum(weights) > .5:
            continue
        prediction = (1-sum(weights))*parent
        for weight, p in zip(weights, candidates):
            prediction = prediction + weight*p
        results.append(dict(weights=dict(zip(KINDS, weights)),
            valid_hour_cv_mae=float(np.mean(abs(prediction[scope]-y[scope]))),
            diagnostic_cv_mae=float(np.mean(abs(prediction[dev]-y[dev]))),
            fold_mae=[float(np.mean(abs(prediction[f['valid']]-y[f['valid']])))
                      for f in folds['folds']]))
    results.sort(key=lambda r:r['valid_hour_cv_mae'])
    config = dict(results[0], grid_size=len(results), selection_metric='valid_hour_cv_mae',
        previous_cv_mae=float(np.mean(abs(parent[dev]-y[dev]))),
        previous_valid_hour_cv_mae=float(np.mean(abs(parent[scope]-y[scope]))),
        models=[dict(kind=kind, weight=results[0]['weights'][kind],
            iterations=int(np.median(counts)))
            for kind, (_, counts) in zip(KINDS, cached) if results[0]['weights'][kind]],
        target_public_mae=74, public_mae=None, input_signature=cache_key())
    (ROOT/'configs/profile_ensemble.json').write_text(json.dumps(config, indent=2)+'\n')
    (ROOT/'reports/profile_ensemble_selection.json').write_text(json.dumps(results, indent=2)+'\n')
    print('Frozen selection', config, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--search', action='store_true')
    parser.add_argument('--select-cached', action='store_true')
    args = parser.parse_args()
    a = pd.read_csv(ROOT/'data/train.csv')
    test = pd.read_csv(ROOT/'data/test.csv')
    y = a[TARGET].to_numpy()
    folds = json.loads((ROOT/'reports/folds.json').read_text())
    context = build_context(a, test)
    weather = build_reference(a, test)
    hp, parent, bias, previous, configs = parent_data(a, y, folds)
    if args.search:
        for kind in KINDS:
            p = np.full(len(a), np.nan)
            counts = []
            for fold in folds['folds']:
                va = np.asarray(fold['valid'])
                model, n = fit_candidate(kind, MAXIMUM[kind], a, y, fold['train'], context, weather, va)
                p[va] = model.predict(a.iloc[va])
                counts.append(n)
                print(kind, n, float(np.mean(abs(p[va]-y[va]))), flush=True)
            np.savez(ROOT/f'reports/context_profile_{kind}.npz', p=p, iterations=counts,
                     fingerprint=np.asarray(cache_key()))
    if args.search or args.select_cached:
        select(a, y, folds, parent)
        return
    config = json.loads((ROOT/'configs/profile_ensemble.json').read_text())
    assert config['input_signature'] == cache_key(), 'Selection inputs changed; rerun --search'
    dev = np.asarray(folds['development_indices'])
    hold = np.asarray(folds['holdout_indices'])
    from .holdout import histogram_holdout
    raw_holdout = histogram_holdout(a, context_features(a, context), y, folds, previous, configs)
    x, valid = design(a, hp, bias['grouping'], bias['power'])
    correction = fit_correction(x, y, hp, a, dev, valid, bias['alpha'])
    hold_x, _ = design(a.iloc[hold], raw_holdout, bias['grouping'], bias['power'])
    old_holdout = postprocess(raw_holdout+correction.predict(hold_x), a.iloc[hold])
    old_score = float(np.mean(abs(old_holdout-y[hold])))
    expected = json.loads((ROOT/'reports/demand_bias_validation.json').read_text())['holdout_mae']
    np.testing.assert_allclose(old_score, expected, rtol=0, atol=1e-8)
    prediction = (1-sum(s['weight'] for s in config['models'])) * old_holdout
    for spec in config['models']:
        model, _ = fit_candidate(spec['kind'], spec['iterations'], a, y, dev, context, weather)
        prediction += spec['weight']*model.predict(a.iloc[hold])
        print('Validated', spec['kind'], flush=True)
    score = float(np.mean(abs(prediction-y[hold])))
    valid_hours = a.iloc[hold][HOUR].between(0, 23).to_numpy()
    report = dict(config, previous_holdout_mae=old_score, holdout_mae=score,
        same_previously_published_holdout=True, holdout_rows=len(hold), test_rows=len(test),
        previous_valid_hour_holdout_mae=float(np.mean(abs(old_holdout[valid_hours]-y[hold][valid_hours]))),
        valid_hour_holdout_mae=float(np.mean(abs(prediction[valid_hours]-y[hold][valid_hours]))),
        accepted=score < old_score)
    if report['accepted']:
        models = []
        for spec in config['models']:
            model, _ = fit_candidate(spec['kind'], spec['iterations'], a, y,
                                    np.arange(len(a)), context, weather)
            models.append(model)
            print('Refitted', spec['kind'], flush=True)
        predictor = ProfileBlendPredictor(load_predictor(ROOT/'models/demand_bias_pipeline.joblib'),
                                         models, [s['weight'] for s in config['models']])
        path = ROOT/'models/profile_ensemble_pipeline.joblib'
        joblib.dump(predictor, path, compress=3)
        sample = pd.read_csv(ROOT/'data/sample_submission.csv')
        submission = make_submission(predictor, test, sample)
        repeated = make_submission(joblib.load(path), test, sample)
        np.testing.assert_allclose(submission[TARGET], repeated[TARGET], rtol=0, atol=1e-8)
        submission.to_csv(ROOT/'submissions/submission_profile_ensemble.csv', index=False)
        report['serialization_max_difference'] = float(abs(submission[TARGET]-repeated[TARGET]).max())
    (ROOT/'reports/profile_ensemble_validation.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
