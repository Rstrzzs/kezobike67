"""Fit calendar residual offsets from development OOF, then check held-out days."""
import argparse
import json
import joblib
import numpy as np
import pandas as pd
from .pipeline import *
from .hour_bias_model import group_keys, fit_offsets, HourBiasPredictor
from .context import context_features


def load_oof(a, previous, refined, calibrated, power, small, histogram):
    p = refined['base_weight']*previous.oof_prediction.to_numpy()
    for spec in refined['models']:
        p += spec['weight']*np.load(ROOT/'reports'/('context_refined_'+spec['name']+'.npz'))['p']
    p = power['base_weight']*postprocess(calibrated['scale']*p+calibrated['offset'], a)
    for spec in power['models']:
        path = ROOT/'reports'/('context_power_'+spec['kind']+'_'+str(spec['power'])+'.npz')
        p += spec['weight']*np.load(path)['p']
    p = histogram['base_weight']*(small['base_weight']*p
        + small['weight']*np.load(ROOT/'reports/context_small_trees.npz')['p'])
    for spec in histogram['models']:
        p += spec['weight']*np.load(ROOT/'reports'/('context_histogram_'+str(spec['leaves'])+'.npz'))['p']
    return p


def search(a, y, p, folds):
    dev = np.array(folds['development_indices'])
    candidates = []
    for mode in ['hour', 'hour_work', 'season_hour', 'season_hour_work']:
        for prior in [0, 50, 150, 500]:
            q = np.full(len(a), np.nan)
            for fold in folds['folds']:
                va = np.array(fold['valid'])
                tr = np.setdiff1d(dev, va)
                offsets = fit_offsets(a.iloc[tr], y[tr], p[tr], mode, prior)
                shift = group_keys(a.iloc[va], mode).map(offsets).fillna(0).to_numpy()
                q[va] = postprocess(p[va]+shift, a.iloc[va])
            score = float(np.mean(abs(q[dev]-y[dev])))
            candidates.append(dict(mode=mode, prior=prior, diagnostic_cv_mae=score,
                fold_mae=[float(np.mean(abs(q[f['valid']]-y[f['valid']]))) for f in folds['folds']]))
    config = min(candidates, key=lambda row: row['diagnostic_cv_mae'])
    config.update(grid_size=len(candidates), previous_cv_mae=float(np.mean(abs(p[dev]-y[dev]))),
                  target_public_range=[74, 75], public_mae=None)
    (ROOT/'configs/hour_bias.json').write_text(json.dumps(config,indent=2))
    print(config,flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--search', action='store_true')
    args = parser.parse_args()
    a = pd.read_csv(ROOT/'data/train.csv')
    test = pd.read_csv(ROOT/'data/test.csv')
    sample = pd.read_csv(ROOT/'data/sample_submission.csv')
    folds = json.loads((ROOT/'reports/folds.json').read_text())
    previous = pd.read_csv(ROOT/'reports/predictions.csv')
    configs = {name: json.loads((ROOT/'configs'/(name+'.json')).read_text())
               for name in ['refined', 'calibrated', 'power', 'small_trees', 'histogram']}
    refined, calibrated, power, small, histogram = [configs[k] for k in configs]
    y = a[TARGET].to_numpy()
    p = load_oof(a, previous, refined, calibrated, power, small, histogram)
    if args.search:
        search(a, y, p, folds)
        return
    config = json.loads((ROOT/'configs/hour_bias.json').read_text())
    dev = np.array(folds['development_indices'])
    hold = folds['holdout_indices']
    offsets = fit_offsets(a.iloc[dev], y[dev], p[dev], config['mode'], config['prior'])
    base = load_predictor(ROOT/'models/histogram_pipeline.joblib')
    x = context_features(a, base.context)
    from .holdout import histogram_holdout
    hp = histogram_holdout(a, x, y, folds, previous, configs)
    old_score = float(np.mean(abs(hp-y[hold])))
    expected = json.loads((ROOT/'reports/histogram_validation.json').read_text())['holdout_mae']
    np.testing.assert_allclose(old_score, expected, rtol=0, atol=1e-8)
    shift = group_keys(a.iloc[hold], config['mode']).map(offsets).fillna(0).to_numpy()
    q = postprocess(hp+shift, a.iloc[hold])
    score = float(np.mean(abs(q-y[hold])))
    print('Holdout before/after',old_score,score,flush=True)
    predictor = HourBiasPredictor(base, config['mode'], offsets)
    path = ROOT/'models/hour_bias_pipeline.joblib'
    joblib.dump(predictor,path,compress=3)
    submission = make_submission(predictor,test,sample)
    repeated = make_submission(joblib.load(path),test,sample)
    np.testing.assert_allclose(submission[TARGET],repeated[TARGET],rtol=0,atol=1e-8)
    submission.to_csv(ROOT/'submissions/submission_hour_bias.csv',index=False)
    report = dict(config, previous_holdout_mae=old_score,holdout_mae=score,
        offsets=offsets,offset_fit_rows=int((a.iloc[dev][OPEN].eq('Да') & group_keys(a.iloc[dev],config['mode']).ne('unknown')).sum()),holdout_rows=len(hold),test_rows=len(test),
        same_previously_published_holdout=True,
        serialization_max_difference=float(abs(submission[TARGET]-repeated[TARGET]).max()))
    (ROOT/'reports/hour_bias_validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
