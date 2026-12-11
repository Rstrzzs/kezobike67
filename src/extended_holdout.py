"""Reproduce the 73.20 holdout and keep its components for fair comparisons."""
import hashlib
import os
from .pipeline import *
from .context import build_context
from .repaired_weather import build_reference
from .profile_holdout import profile_holdout
from .extended_ensemble import signature, profile_oof, cached, fit_extended
from .demand_bias import fit_correction
from .demand_bias_model import design


def fingerprint():
    digest = hashlib.sha256(signature().encode())
    for name in ['src/extended_holdout.py', 'configs/extended_ensemble.json',
                 'reports/extended_ensemble_validation.json', 'models/extended_ensemble_pipeline.joblib']:
        digest.update((ROOT/name).read_bytes())
    return digest.hexdigest()


def extended_holdout(a, folds):
    cfg = json.loads((ROOT/'configs/extended_ensemble.json').read_text())
    expected = json.loads((ROOT/'reports/extended_ensemble_validation.json').read_text())['holdout_mae']
    hold = np.asarray(folds['holdout_indices'])
    names = ['profile']+[s['kind'] for s in cfg['models']]
    cache = ROOT/'reports/context_extended_holdout.npz'
    key = fingerprint()
    if cache.exists():
        try:
            with np.load(cache, allow_pickle=False) as saved:
                p, components = saved['prediction'], saved['components']
                if (str(saved['fingerprint']) == key and list(saved['names']) == names
                        and np.array_equal(saved['indices'], hold) and p.shape == hold.shape
                        and components.shape == (len(names), len(hold))
                        and np.isfinite(p).all() and np.isfinite(components).all()):
                    np.testing.assert_allclose(np.mean(abs(p-a[TARGET].to_numpy()[hold])),
                                               expected, rtol=0, atol=1e-8)
                    print('Loaded verified extended holdout cache', flush=True)
                    return p, dict(zip(names, components))
        except (OSError, ValueError, KeyError, AssertionError):
            pass
    y = a[TARGET].to_numpy()
    dev = np.asarray(folds['development_indices'])
    test = pd.read_csv(ROOT/'data/test.csv')
    context, weather = build_context(a, test), build_reference(a, test)
    components = {'profile': profile_holdout(a, folds)}
    p = cfg['base_weight']*components['profile']
    oof = cfg['base_weight']*profile_oof(a, y, folds)
    for spec in cfg['models']:
        model, _ = fit_extended(spec['kind'], spec['iterations'], a, y, dev, context, weather)
        assert not set(model.observed[DAY]) & set(a.iloc[hold][DAY])
        components[spec['kind']] = model.predict(a.iloc[hold])
        p += spec['weight']*components[spec['kind']]
        oof += spec['weight']*cached(spec['kind'], a, folds)[0]
    if cfg['correction'] is not None:
        c = cfg['correction']
        x, valid = design(a, oof, c['grouping'], c['power'])
        correction = fit_correction(x, y, oof, a, dev, valid, c['alpha'])
        hx, _ = design(a.iloc[hold], p, c['grouping'], c['power'])
        p = postprocess(p+correction.predict(hx), a.iloc[hold])
    np.testing.assert_allclose(np.mean(abs(p-y[hold])), expected, rtol=0, atol=1e-8)
    temporary = cache.with_name(cache.stem+'.'+str(os.getpid())+'.npz')
    np.savez(temporary, prediction=p, components=np.stack([components[k] for k in names]),
             names=np.asarray(names), indices=hold, fingerprint=np.asarray(key))
    temporary.replace(cache)
    return p, components


if __name__ == '__main__':
    a = pd.read_csv(ROOT/'data/train.csv')
    folds = json.loads((ROOT/'reports/folds.json').read_text())
    p, _ = extended_holdout(a, folds)
    print('Verified holdout MAE', float(np.mean(abs(p-a[TARGET].to_numpy()[folds['holdout_indices']]))))
