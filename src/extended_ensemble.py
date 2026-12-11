"""Evaluate weather analogs and daily activity using the existing day folds."""
import argparse
import hashlib
import itertools
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.ensemble import HistGradientBoostingRegressor
from .pipeline import *
from .context import build_context
from .profile_ensemble import cache_key, parent_data, read_candidate
from .profile_models import ProfileBlendPredictor
from .profile_holdout import profile_holdout
from .repaired_weather import build_reference, repair
from .demand_neighbors import reference
from .extended_profiles import ExtendedCandidate, extended_matrix, fit_daily
from .target_models import root_mae
from .demand_bias import fit_correction
from .demand_bias_model import design, DemandBiasPredictor

KINDS = ['analog', 'normalized', 'histogram']
CATEGORIES = [HOUR, WEEKDAY, 'hour_workday', 'hour_weekday', 'hour_season', 'hour_three_type']


def signature():
    digest = hashlib.sha256(cache_key().encode())
    for name in ['src/extended_profiles.py', 'src/extended_ensemble.py', 'src/profile_holdout.py',
                 'configs/profile_ensemble.json', 'reports/profile_ensemble_validation.json',
                 'models/profile_ensemble_pipeline.joblib']:
        digest.update((ROOT/name).read_bytes())
    return digest.hexdigest()


def profile_oof(a, y, folds):
    _, parent, _, _, _ = parent_data(a, y, folds)
    cfg = json.loads((ROOT/'configs/profile_ensemble.json').read_text())
    p = (1-sum(s['weight'] for s in cfg['models'])) * parent
    for spec in cfg['models']:
        p += spec['weight']*read_candidate(spec['kind'], a, folds)[0]
    np.testing.assert_allclose(np.mean(abs(p[folds['development_indices']]-y[folds['development_indices']])),
                               cfg['diagnostic_cv_mae'], rtol=0, atol=1e-8)
    return p


def fit_extended(kind, iterations, a, y, tr, context, weather, va=None, parent=None):
    tr = np.asarray(tr)
    tr = tr[a.iloc[tr][OPEN].eq('Да').to_numpy()]
    observed = reference(a.iloc[tr], weather)
    base, daily = fit_daily(a.iloc[tr], context, weather) if kind != 'analog' else (None, None)
    if va is not None:
        assert not set(observed[DAY]) & set(a.iloc[va][DAY])
        if daily is not None:
            assert not set(daily[DAY]) & set(a.iloc[va][DAY])
    xt = extended_matrix(kind, a.iloc[tr], context, weather, observed, base, daily)
    xv = extended_matrix(kind, a.iloc[va], context, weather, observed, base, daily) if va is not None else None
    fixed = repair(a.iloc[tr], weather)
    weight = 1/fixed.groupby([DAY, HOUR])[DAY].transform('size').to_numpy()
    if kind == 'histogram':
        cats = np.array([c in CATEGORIES for c in xt])
        model = HistGradientBoostingRegressor(loss='squared_error', max_iter=iterations,
            max_leaf_nodes=15, min_samples_leaf=15, learning_rate=.05, l2_regularization=3,
            categorical_features=cats, early_stopping=False, warm_start=va is not None,
            random_state=2028)
        if va is not None:
            best, count = float('inf'), None
            scope = a.iloc[va][HOUR].between(0, 23).to_numpy()
            for n in range(300, iterations+1, 300):
                model.set_params(max_iter=n)
                model.fit(xt.to_numpy(), np.sqrt(y[tr]), sample_weight=weight)
                p = postprocess(np.maximum(model.predict(xv.to_numpy()), 0)**2, a.iloc[va])
                q = .875*parent[va]+.125*p
                score = float(np.mean(abs(q[scope]-y[va][scope])))
                if score < best:
                    best, count = score, n
            # Refit the selected count so the returned predictor matches cached OOF.
            if count != iterations:
                model.set_params(max_iter=count, warm_start=False)
                model.fit(xt.to_numpy(), np.sqrt(y[tr]), sample_weight=weight)
        else:
            model.fit(xt.to_numpy(), np.sqrt(y[tr]), sample_weight=weight)
            count = iterations
    else:
        cats = [list(xt).index(c) for c in CATEGORIES]
        model = LGBMRegressor(n_estimators=iterations, num_leaves=31, min_child_samples=10,
            learning_rate=.03, objective='regression_l1', metric='None', reg_lambda=3,
            extra_trees=True, min_data_per_group=5, cat_smooth=10, max_cat_threshold=64,
            n_jobs=1, verbosity=-1, random_state=2028)
        kwargs = {}
        if va is not None:
            kwargs.update(eval_set=[(xv.to_numpy(), np.sqrt(y[va]))],
                eval_sample_weight=[a.iloc[va][OPEN].eq('Да').astype(float)], eval_metric=root_mae,
                callbacks=[early_stopping(800, first_metric_only=True, verbose=False), log_evaluation(0)])
        model.fit(xt.to_numpy(), np.sqrt(y[tr]), sample_weight=weight, categorical_feature=cats, **kwargs)
        count = model.best_iteration_ if va is not None else iterations
    return ExtendedCandidate(model, kind, context, weather, observed, base, daily), count


def cached(kind, a, folds):
    with np.load(ROOT/f'reports/context_extended_{kind}.npz', allow_pickle=False) as saved:
        assert str(saved['fingerprint']) == signature(), 'Stale extended OOF; rerun --search'
        p, counts = saved['p'], saved['iterations']
    assert p.shape == (len(a),) and np.isfinite(p[folds['development_indices']]).all()
    assert len(counts) == len(folds['folds'])
    return p, counts


def metrics(p, a, y, folds):
    dev = np.asarray(folds['development_indices'])
    scope = dev[a.iloc[dev][HOUR].between(0, 23).to_numpy()]
    return dict(diagnostic_cv_mae=float(np.mean(abs(p[dev]-y[dev]))),
        valid_hour_cv_mae=float(np.mean(abs(p[scope]-y[scope]))),
        fold_mae=[float(np.mean(abs(p[f['valid']]-y[f['valid']]))) for f in folds['folds']])


def select(a, y, folds, parent):
    candidates = [cached(kind, a, folds) for kind in KINDS]
    rows = []
    for weights in itertools.product([0, .0625, .125, .25], repeat=3):
        if sum(weights) > .375:
            continue
        p = (1-sum(weights))*parent
        for w, (pred, _) in zip(weights, candidates):
            p = p+w*pred
        rows.append(dict(weights=dict(zip(KINDS, weights)), **metrics(p, a, y, folds)))
    rows.sort(key=lambda r:r['valid_hour_cv_mae'])
    weights = rows[0]['weights']
    p = (1-sum(weights.values()))*parent
    for kind, (pred, _) in zip(KINDS, candidates):
        p += weights[kind]*pred
    options = [dict(correction=None, **metrics(p, a, y, folds))]
    dev = np.asarray(folds['development_indices'])
    for grouping, power, alpha in itertools.product(['work', 'three', 'weekday'], [1, 1.5], [.001, .002, .003, .006]):
        x, valid = design(a, p, grouping, power)
        q = np.full(len(a), np.nan)
        for fold in folds['folds']:
            va = np.asarray(fold['valid'])
            model = fit_correction(x, y, p, a, np.setdiff1d(dev, va), valid, alpha)
            q[va] = postprocess(p[va]+model.predict(x[va]), a.iloc[va])
        options.append(dict(correction=dict(grouping=grouping, power=power, alpha=alpha),
                            **metrics(q, a, y, folds)))
    options.sort(key=lambda r:r['valid_hour_cv_mae'])
    config = dict(options[0], weights=weights, base_weight=1-sum(weights.values()),
        models=[dict(kind=k, weight=weights[k], iterations=int(np.median(counts)))
                for k, (_, counts) in zip(KINDS, candidates) if weights[k]],
        previous_cv=metrics(parent, a, y, folds), raw_blend_cv=metrics(p, a, y, folds),
        weight_grid_size=len(rows), correction_grid_size=len(options),
        selection_metric='valid_hour_cv_mae', input_signature=signature(),
        target_public_mae=72.5, public_mae=None)
    (ROOT/'configs/extended_ensemble.json').write_text(json.dumps(config, indent=2)+'\n')
    (ROOT/'reports/extended_ensemble_selection.json').write_text(json.dumps(
        dict(weights=rows, corrections=options), indent=2)+'\n')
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
    context, weather = build_context(a, test), build_reference(a, test)
    parent = profile_oof(a, y, folds)
    if args.search:
        for kind in KINDS:
            p, counts = np.full(len(a), np.nan), []
            for fold in folds['folds']:
                va = np.asarray(fold['valid'])
                model, n = fit_extended(kind, 1200 if kind == 'histogram' else 18000,
                    a, y, fold['train'], context, weather, va, parent)
                p[va] = model.predict(a.iloc[va])
                counts.append(n)
                print(kind, n, float(np.mean(abs(p[va]-y[va]))), flush=True)
            np.savez(ROOT/f'reports/context_extended_{kind}.npz', p=p, iterations=counts,
                     fingerprint=np.asarray(signature()))
    if args.search or args.select_cached:
        select(a, y, folds, parent)
        return
    cfg = json.loads((ROOT/'configs/extended_ensemble.json').read_text())
    assert cfg['input_signature'] == signature(), 'Selection inputs changed'
    dev, hold = np.asarray(folds['development_indices']), np.asarray(folds['holdout_indices'])
    old = profile_holdout(a, folds)
    prediction = cfg['base_weight']*old
    oof = cfg['base_weight']*parent
    for spec in cfg['models']:
        model, _ = fit_extended(spec['kind'], spec['iterations'], a, y, dev, context, weather)
        assert not set(model.observed[DAY]) & set(a.iloc[hold][DAY])
        prediction += spec['weight']*model.predict(a.iloc[hold])
        oof += spec['weight']*cached(spec['kind'], a, folds)[0]
        print('Validated', spec['kind'], flush=True)
    correction = None
    if cfg['correction'] is not None:
        c = cfg['correction']
        x, valid = design(a, oof, c['grouping'], c['power'])
        correction = fit_correction(x, y, oof, a, dev, valid, c['alpha'])
        hx, _ = design(a.iloc[hold], prediction, c['grouping'], c['power'])
        prediction = postprocess(prediction+correction.predict(hx), a.iloc[hold])
    scope = a.iloc[hold][HOUR].between(0, 23).to_numpy()
    score = float(np.mean(abs(prediction-y[hold])))
    clean_score = float(np.mean(abs(prediction[scope]-y[hold][scope])))
    old_score = float(np.mean(abs(old-y[hold])))
    old_clean = float(np.mean(abs(old[scope]-y[hold][scope])))
    report = dict(cfg, holdout_mae=score, previous_holdout_mae=old_score,
        valid_hour_holdout_mae=clean_score, previous_valid_hour_holdout_mae=old_clean,
        same_previously_published_holdout=True, holdout_rows=len(hold), test_rows=len(test),
        accepted=score < old_score and clean_score < old_clean)
    print('Frozen holdout result', score, 'previous', old_score, flush=True)
    if report['accepted']:
        models = []
        for spec in cfg['models']:
            model, _ = fit_extended(spec['kind'], spec['iterations'], a, y,
                                    np.arange(len(a)), context, weather)
            models.append(model)
            print('Refitted', spec['kind'], flush=True)
        predictor = ProfileBlendPredictor(load_predictor(ROOT/'models/profile_ensemble_pipeline.joblib'),
                                         models, [s['weight'] for s in cfg['models']])
        if correction is not None:
            c = cfg['correction']
            predictor = DemandBiasPredictor(predictor, correction, c['grouping'], c['power'])
        path = ROOT/'models/extended_ensemble_pipeline.joblib'
        joblib.dump(predictor, path, compress=('xz', 3))
        sample = pd.read_csv(ROOT/'data/sample_submission.csv')
        submission = make_submission(predictor, test, sample)
        repeated = make_submission(joblib.load(path), test, sample)
        np.testing.assert_allclose(submission[TARGET], repeated[TARGET], rtol=0, atol=1e-8)
        submission.to_csv(ROOT/'submissions/submission_extended_ensemble.csv', index=False)
        report['serialization_max_difference'] = float(abs(submission[TARGET]-repeated[TARGET]).max())
        report['model_bytes'] = path.stat().st_size
    (ROOT/'reports/extended_ensemble_validation.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
