"""Compare histogram capacity, losses, and target-free calendar context."""
import argparse
import hashlib
import itertools
from sklearn.ensemble import HistGradientBoostingRegressor
from .pipeline import *
from .context import build_context
from .repaired_weather import build_reference, repair
from .demand_neighbors import reference
from .extended_profiles import ExtendedCandidate, extended_matrix, fit_daily
from .calendar_context import CalendarCandidate, build_auxiliary, calendar_matrix
from .extended_ensemble import profile_oof, cached, fit_extended, metrics, CATEGORIES
from .extended_holdout import extended_holdout, fingerprint
from .profile_models import ProfileBlendPredictor
from .demand_bias import fit_correction
from .demand_bias_model import design, DemandBiasPredictor

SPECS = {
    'shallow': dict(loss='squared_error', leaves=7, stages=[300, 600, 1200, 1800, 2400]),
    'deep': dict(loss='squared_error', leaves=31, stages=[300, 600, 900, 1200]),
    'median': dict(loss='absolute_error', leaves=15, stages=[300, 600, 900, 1200, 1500]),
    'calendar': dict(loss='squared_error', leaves=15, stages=[300, 600, 900, 1200, 1500]),
}
KINDS = ['original']+list(SPECS)


def signature():
    digest = hashlib.sha256(fingerprint().encode())
    for name in ['src/calendar_context.py', 'src/histogram_variants.py']:
        digest.update((ROOT/name).read_bytes())
    return digest.hexdigest()


def current_data(a, y, folds):
    profile = profile_oof(a, y, folds)
    original, _ = cached('histogram', a, folds)
    cfg = json.loads((ROOT/'configs/extended_ensemble.json').read_text())
    assert [s['kind'] for s in cfg['models']] == ['histogram']
    raw = cfg['base_weight']*profile+cfg['weights']['histogram']*original
    c = cfg['correction']
    x, valid = design(a, raw, c['grouping'], c['power'])
    dev = np.asarray(folds['development_indices'])
    current = np.full(len(a), np.nan)
    for fold in folds['folds']:
        va = np.asarray(fold['valid'])
        correction = fit_correction(x, y, raw, a, np.setdiff1d(dev, va), valid, c['alpha'])
        current[va] = postprocess(raw[va]+correction.predict(x[va]), a.iloc[va])
    np.testing.assert_allclose(np.mean(abs(current[dev]-y[dev])), cfg['diagnostic_cv_mae'],
                               rtol=0, atol=1e-8)
    return profile, original, current


def fit_variant(kind, iterations, a, y, tr, context, weather, auxiliary, va=None, parent=None):
    if kind == 'original':
        return fit_extended('histogram', iterations, a, y, tr, context, weather)
    tr = np.asarray(tr)
    tr = tr[a.iloc[tr][OPEN].eq('Да').to_numpy()]
    observed = reference(a.iloc[tr], weather)
    base, daily = fit_daily(a.iloc[tr], context, weather)
    if va is not None:
        assert not set(observed[DAY]) & set(a.iloc[va][DAY])
        assert not set(daily[DAY]) & set(a.iloc[va][DAY])
    def matrix(frame):
        if kind == 'calendar':
            return calendar_matrix(frame, context, weather, observed, base, daily, auxiliary)
        return extended_matrix('histogram', frame, context, weather, observed, base, daily)
    xt = matrix(a.iloc[tr])
    xv = matrix(a.iloc[va]) if va is not None else None
    fixed = repair(a.iloc[tr], weather)
    weight = 1/fixed.groupby([DAY, HOUR])[DAY].transform('size').to_numpy()
    spec = SPECS[kind]
    model = HistGradientBoostingRegressor(loss=spec['loss'], max_iter=iterations,
        max_leaf_nodes=spec['leaves'], min_samples_leaf=15, learning_rate=.05,
        l2_regularization=3, categorical_features=np.array([c in CATEGORIES for c in xt]),
        early_stopping=False, warm_start=va is not None, random_state=2029)
    count = iterations
    if va is not None:
        best = float('inf')
        scope = a.iloc[va][HOUR].between(0, 23).to_numpy()
        for n in spec['stages']:
            model.set_params(max_iter=n)
            model.fit(xt.to_numpy(), np.sqrt(y[tr]), sample_weight=weight)
            p = postprocess(np.maximum(model.predict(xv.to_numpy()), 0)**2, a.iloc[va])
            q = .875*parent[va]+.125*p
            score = float(np.mean(abs(q[scope]-y[va][scope])))
            if score < best:
                best, count = score, n
        if count != spec['stages'][-1]:
            model.set_params(max_iter=count, warm_start=False)
            model.fit(xt.to_numpy(), np.sqrt(y[tr]), sample_weight=weight)
    else:
        model.fit(xt.to_numpy(), np.sqrt(y[tr]), sample_weight=weight)
    candidate = (CalendarCandidate(model, context, weather, observed, base, daily, auxiliary)
                 if kind == 'calendar' else
                 ExtendedCandidate(model, 'histogram', context, weather, observed, base, daily))
    return candidate, count


def read_variant(kind, a, folds):
    if kind == 'original':
        return cached('histogram', a, folds)
    with np.load(ROOT/f'reports/context_variants_{kind}.npz', allow_pickle=False) as saved:
        assert str(saved['fingerprint']) == signature(), 'Stale variant cache; rerun --search'
        p, counts = saved['p'], saved['iterations']
    assert p.shape == (len(a),) and np.isfinite(p[folds['development_indices']]).all()
    assert len(counts) == len(folds['folds'])
    return p, counts


def select(a, y, folds, profile, current):
    candidates = [read_variant(k, a, folds) for k in KINDS]
    rows = []
    for weights in itertools.product([0, .0625, .125, .1875, .25], repeat=len(KINDS)):
        if sum(weights) > .5:
            continue
        p = (1-sum(weights))*profile
        for w, (pred, _) in zip(weights, candidates):
            p += w*pred
        rows.append(dict(weights=dict(zip(KINDS, weights)), **metrics(p, a, y, folds)))
    rows.sort(key=lambda r:r['valid_hour_cv_mae'])
    weights = rows[0]['weights']
    raw = (1-sum(weights.values()))*profile
    for kind, (p, _) in zip(KINDS, candidates):
        raw += weights[kind]*p
    options = [dict(correction=None, **metrics(raw, a, y, folds))]
    dev = np.asarray(folds['development_indices'])
    for grouping, power, alpha in itertools.product(['work', 'three', 'weekday'], [.5, 1, 1.5, 2], [.001, .0015, .002, .003, .006]):
        x, valid = design(a, raw, grouping, power)
        q = np.full(len(a), np.nan)
        for fold in folds['folds']:
            va = np.asarray(fold['valid'])
            correction = fit_correction(x, y, raw, a, np.setdiff1d(dev, va), valid, alpha)
            q[va] = postprocess(raw[va]+correction.predict(x[va]), a.iloc[va])
        options.append(dict(correction=dict(grouping=grouping, power=power, alpha=alpha),
                            **metrics(q, a, y, folds)))
    options.sort(key=lambda r:r['valid_hour_cv_mae'])
    previous = metrics(current, a, y, folds)
    chosen = options[0]
    keep_previous = chosen['valid_hour_cv_mae'] >= previous['valid_hour_cv_mae']
    if keep_previous:
        old = json.loads((ROOT/'configs/extended_ensemble.json').read_text())
        weights = dict.fromkeys(KINDS, 0.)
        weights['original'] = old['weights']['histogram']
        chosen = dict(correction=old['correction'], **previous)
    config = dict(chosen, weights=weights, base_weight=1-sum(weights.values()),
        models=[dict(kind=k, weight=weights[k], iterations=int(np.median(counts)))
                for k, (_, counts) in zip(KINDS, candidates) if weights[k]],
        previous_cv=previous, weight_grid_size=len(rows), correction_grid_size=len(options),
        selection_metric='valid_hour_cv_mae', keep_previous=keep_previous,
        target_local_mae=72.8, public_mae=None, input_signature=signature())
    (ROOT/'configs/histogram_variants.json').write_text(json.dumps(config, indent=2)+'\n')
    (ROOT/'reports/histogram_variants_selection.json').write_text(json.dumps(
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
    profile, original, current = current_data(a, y, folds)
    context, weather = build_context(a, test), build_reference(a, test)
    auxiliary = build_auxiliary(a, test, weather)
    if args.search:
        for kind, spec in SPECS.items():
            p, counts = np.full(len(a), np.nan), []
            for fold in folds['folds']:
                va = np.asarray(fold['valid'])
                model, n = fit_variant(kind, spec['stages'][-1], a, y, fold['train'],
                                      context, weather, auxiliary, va, current)
                p[va] = model.predict(a.iloc[va])
                counts.append(n)
                print(kind, n, float(np.mean(abs(p[va]-y[va]))), flush=True)
            np.savez(ROOT/f'reports/context_variants_{kind}.npz', p=p, iterations=counts,
                     fingerprint=np.asarray(signature()))
    if args.search or args.select_cached:
        select(a, y, folds, profile, current)
        return
    cfg = json.loads((ROOT/'configs/histogram_variants.json').read_text())
    assert cfg['input_signature'] == signature(), 'Selection inputs changed'
    old, components = extended_holdout(a, folds)
    hold, dev = np.asarray(folds['holdout_indices']), np.asarray(folds['development_indices'])
    prediction = cfg['base_weight']*components['profile']
    oof = cfg['base_weight']*profile
    for spec in cfg['models']:
        if spec['kind'] == 'original':
            p = components['histogram']
        else:
            model, _ = fit_variant(spec['kind'], spec['iterations'], a, y, dev,
                                   context, weather, auxiliary)
            assert not set(model.observed[DAY]) & set(a.iloc[hold][DAY])
            p = model.predict(a.iloc[hold])
        prediction += spec['weight']*p
        oof += spec['weight']*read_variant(spec['kind'], a, folds)[0]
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
    clean = float(np.mean(abs(prediction[scope]-y[hold][scope])))
    old_score = float(np.mean(abs(old-y[hold])))
    old_clean = float(np.mean(abs(old[scope]-y[hold][scope])))
    report = dict(cfg, holdout_mae=score, previous_holdout_mae=old_score,
        valid_hour_holdout_mae=clean, previous_valid_hour_holdout_mae=old_clean,
        holdout_rows=len(hold), test_rows=len(test), same_previously_published_holdout=True,
        target_reached=score <= cfg['target_local_mae'],
        accepted=not cfg['keep_previous'] and score < old_score and clean < old_clean)
    print('Frozen holdout result', score, 'previous', old_score, flush=True)
    if report['accepted']:
        models = []
        for spec in cfg['models']:
            model, _ = fit_variant(spec['kind'], spec['iterations'], a, y,
                                   np.arange(len(a)), context, weather, auxiliary)
            models.append(model)
            print('Refitted', spec['kind'], flush=True)
        predictor = ProfileBlendPredictor(load_predictor(ROOT/'models/profile_ensemble_pipeline.joblib'),
                                         models, [s['weight'] for s in cfg['models']])
        if correction is not None:
            c = cfg['correction']
            predictor = DemandBiasPredictor(predictor, correction, c['grouping'], c['power'])
        path = ROOT/'models/histogram_variants_pipeline.joblib'
        joblib.dump(predictor, path, compress=('xz', 3))
        sample = pd.read_csv(ROOT/'data/sample_submission.csv')
        submission = make_submission(predictor, test, sample)
        repeated = make_submission(joblib.load(path), test, sample)
        np.testing.assert_allclose(submission[TARGET], repeated[TARGET], rtol=0, atol=1e-8)
        submission.to_csv(ROOT/'submissions/submission_histogram_variants.csv', index=False)
        report['serialization_max_difference'] = float(abs(submission[TARGET]-repeated[TARGET]).max())
    (ROOT/'reports/histogram_variants_validation.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
