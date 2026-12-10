"""Reproduce the histogram holdout predictions and cache verified results locally."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import numpy as np
from .pipeline import ROOT, OPEN, TARGET, postprocess
from .refine import fit_model, predict_model
from .power import fit as fit_power
from .small_trees import fit as fit_small
from .histogram import fit as fit_histogram


def fingerprint():
    digest = hashlib.sha256()
    names = ['data/train.csv', 'reports/folds.json', 'models/histogram_pipeline.joblib',
             'reports/histogram_validation.json', 'requirements.txt',
             'src/holdout.py', 'src/refine.py', 'src/power.py', 'src/small_trees.py',
             'src/histogram.py', 'src/context.py', 'src/pipeline.py',
             'src/target_models.py', 'src/histogram_model.py', 'src/smooth.py']
    names += ['configs/'+name+'.json' for name in
              ['refined', 'calibrated', 'power', 'small_trees', 'histogram']]
    for name in names:
        digest.update(name.encode())
        digest.update((ROOT/name).read_bytes())
    for name in ['numpy', 'pandas', 'scikit-learn', 'catboost', 'lightgbm']:
        digest.update(importlib.metadata.version(name).encode())
    return digest.hexdigest()


def histogram_holdout(a, x, y, folds, previous, configs):
    hold = np.asarray(folds['holdout_indices'])
    expected = json.loads((ROOT/'reports/histogram_validation.json').read_text())['holdout_mae']
    cache = ROOT/'reports/context_histogram_holdout.npz'
    key = fingerprint()
    if cache.exists():
        try:
            with np.load(cache, allow_pickle=False) as saved:
                p = saved['prediction']
                if (str(saved['fingerprint']) == key
                        and np.array_equal(saved['indices'], hold)
                        and p.shape == hold.shape and np.isfinite(p).all()):
                    np.testing.assert_allclose(np.mean(abs(p-y[hold])), expected, rtol=0, atol=1e-8)
                    print('Loaded verified holdout cache', flush=True)
                    return p
        except (OSError, ValueError, KeyError, AssertionError):
            pass
    dev = np.asarray(folds['development_indices'])
    dev = dev[a.iloc[dev][OPEN].to_numpy() == 'Да']
    refined, calibrated, power, small, histogram = [
        configs[name] for name in ['refined', 'calibrated', 'power', 'small_trees', 'histogram']]
    hp = refined['base_weight']*previous.holdout_prediction.iloc[hold].to_numpy()
    for spec in refined['models']:
        model, _ = fit_model(spec['name'], spec['iterations'], x.iloc[dev], y[dev])
        hp += spec['weight']*predict_model(model, spec['name'], x.iloc[hold], a.iloc[hold])
        print('Validated base', spec['name'], flush=True)
    hp = power['base_weight']*postprocess(calibrated['scale']*hp+calibrated['offset'], a.iloc[hold])
    for spec in power['models']:
        model, _ = fit_power(spec, x.iloc[dev], y[dev])
        hp += spec['weight']*postprocess(model.predict(x.iloc[hold]), a.iloc[hold])
    model, _ = fit_small(small['iterations'], x.iloc[dev], y[dev])
    hp = histogram['base_weight']*(small['base_weight']*hp
         +small['weight']*postprocess(model.predict(x.iloc[hold]), a.iloc[hold]))
    for spec in histogram['models']:
        model = fit_histogram(spec['leaves'], spec['iterations'], x.iloc[dev], y[dev])
        hp += spec['weight']*postprocess(model.predict(x.iloc[hold]), a.iloc[hold])
    np.testing.assert_allclose(np.mean(abs(hp-y[hold])), expected, rtol=0, atol=1e-8)
    temporary = cache.with_name(cache.stem+'.'+str(os.getpid())+'.npz')
    np.savez(temporary, prediction=hp, indices=hold, fingerprint=np.asarray(key))
    temporary.replace(cache)
    return hp
