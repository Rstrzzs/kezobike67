"""Small affine calibration selected on development OOF, evaluated after freezing."""
import argparse
import json
import joblib
import numpy as np
import pandas as pd
from .pipeline import *
from .context import context_features
from .refine import fit_model, predict_model


from .calibrated_predictor import CalibratedPredictor


def search(a, y, folds, previous, refined):
    p = refined['base_weight'] * previous.oof_prediction.to_numpy()
    for spec in refined['models']:
        path = ROOT / 'reports' / ('context_refined_' + spec['name'] + '.npz')
        p += spec['weight'] * np.load(path)['p']
    scores = []
    dev = folds['development_indices']
    for scale in np.arange(.97, 1.051, .005):
        for offset in range(-10, 11, 2):
            q = postprocess(scale * p + offset, a)
            scores.append((float(np.mean(abs(q[dev] - y[dev]))), float(scale), offset,
                [float(np.mean(abs(q[f['valid']] - y[f['valid']]))) for f in folds['folds']]))
    score, scale, offset, fold_scores = min(scores)
    config = dict(cv_mae=score, scale=scale, offset=offset, fold_mae=fold_scores,
        grid_size=len(scores), target_public_mae=73, public_mae=None)
    (ROOT / 'configs/calibrated.json').write_text(json.dumps(config, indent=2))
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
    y = a[TARGET].to_numpy()
    if args.search:
        search(a, y, folds, previous, refined)
        return
    config = json.loads((ROOT / 'configs/calibrated.json').read_text())
    base = load_predictor(ROOT / 'models/refined_pipeline.joblib')
    x = context_features(a, base.context)
    dev = np.array(folds['development_indices'])
    dev = dev[a.iloc[dev][OPEN].to_numpy() == 'Да']
    hold = folds['holdout_indices']
    hp = refined['base_weight'] * previous.holdout_prediction.iloc[hold].to_numpy()
    for spec in refined['models']:
        model, _ = fit_model(spec['name'], spec['iterations'], x.iloc[dev], y[dev])
        hp += spec['weight'] * predict_model(model, spec['name'], x.iloc[hold], a.iloc[hold])
        print('Checked component', spec['name'], flush=True)
    old_score = float(np.mean(abs(hp - y[hold])))
    expected = json.loads((ROOT / 'reports/refined_validation.json').read_text())['holdout_mae']
    np.testing.assert_allclose(old_score, expected, rtol=0, atol=1e-8)
    q = postprocess(config['scale'] * hp + config['offset'], a.iloc[hold])
    score = float(np.mean(abs(q - y[hold])))
    print('Holdout before/after', old_score, score, flush=True)
    predictor = CalibratedPredictor(base, config['scale'], config['offset'])
    path = ROOT / 'models/calibrated_pipeline.joblib'
    joblib.dump(predictor, path, compress=3)
    submission = make_submission(predictor, test, sample)
    repeated = make_submission(joblib.load(path), test, sample)
    np.testing.assert_allclose(submission[TARGET], repeated[TARGET], rtol=0, atol=1e-8)
    submission.to_csv(ROOT / 'submissions/submission_calibrated.csv', index=False)
    report = dict(config, previous_cv_mae=refined['cv_mae'], previous_holdout_mae=old_score,
        holdout_mae=score, holdout_rows=len(hold), test_rows=len(test),
        same_previously_published_holdout=True,
        serialization_max_difference=float(abs(submission[TARGET] - repeated[TARGET]).max()))
    (ROOT / 'reports/calibrated_validation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
