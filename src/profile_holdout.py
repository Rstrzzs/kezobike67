"""Rebuild the frozen profile ensemble using development labels only."""
import hashlib
import os
from .pipeline import *
from .context import build_context, context_features
from .repaired_weather import build_reference
from .profile_ensemble import cache_key, fit_candidate, parent_data
from .demand_bias import fit_correction
from .demand_bias_model import design
from .holdout import histogram_holdout


def fingerprint():
    digest = hashlib.sha256(cache_key().encode())
    for name in ['configs/profile_ensemble.json', 'reports/profile_ensemble_validation.json',
                 'models/profile_ensemble_pipeline.joblib', 'src/profile_holdout.py']:
        digest.update((ROOT/name).read_bytes())
    return digest.hexdigest()


def profile_holdout(a, folds):
    """Never substitute predictions of the all-train deployment model here."""
    config = json.loads((ROOT/'configs/profile_ensemble.json').read_text())
    expected = json.loads((ROOT/'reports/profile_ensemble_validation.json').read_text())['holdout_mae']
    hold = np.asarray(folds['holdout_indices'])
    key = fingerprint()
    cache = ROOT/'reports/context_profile_holdout.npz'
    if cache.exists():
        try:
            with np.load(cache, allow_pickle=False) as saved:
                p = saved['prediction']
                if (str(saved['fingerprint']) == key and np.array_equal(saved['indices'], hold)
                        and p.shape == hold.shape and np.isfinite(p).all()):
                    np.testing.assert_allclose(np.mean(abs(p-a[TARGET].to_numpy()[hold])),
                                               expected, rtol=0, atol=1e-8)
                    print('Loaded verified profile holdout cache', flush=True)
                    return p
        except (OSError, ValueError, KeyError, AssertionError):
            pass
    y = a[TARGET].to_numpy()
    dev = np.asarray(folds['development_indices'])
    context = build_context(a, pd.read_csv(ROOT/'data/test.csv'))
    weather = build_reference(a, pd.read_csv(ROOT/'data/test.csv'))
    hp, _, bias, previous, configs = parent_data(a, y, folds)
    raw = histogram_holdout(a, context_features(a, context), y, folds, previous, configs)
    x, valid = design(a, hp, bias['grouping'], bias['power'])
    correction = fit_correction(x, y, hp, a, dev, valid, bias['alpha'])
    hx, _ = design(a.iloc[hold], raw, bias['grouping'], bias['power'])
    parent = postprocess(raw+correction.predict(hx), a.iloc[hold])
    p = (1-sum(s['weight'] for s in config['models'])) * parent
    for spec in config['models']:
        model, _ = fit_candidate(spec['kind'], spec['iterations'], a, y, dev, context, weather)
        p += spec['weight']*model.predict(a.iloc[hold])
        print('Rebuilt frozen holdout', spec['kind'], flush=True)
    np.testing.assert_allclose(np.mean(abs(p-y[hold])), expected, rtol=0, atol=1e-8)
    temporary = cache.with_name(cache.stem+'.'+str(os.getpid())+'.npz')
    np.savez(temporary, prediction=p, indices=hold, fingerprint=np.asarray(key))
    temporary.replace(cache)
    return p


if __name__ == '__main__':
    a = pd.read_csv(ROOT/'data/train.csv')
    folds = json.loads((ROOT/'reports/folds.json').read_text())
    p = profile_holdout(a, folds)
    print('Verified holdout MAE', float(np.mean(abs(p-a[TARGET].to_numpy()[folds['holdout_indices']]))))
