"""Refit the frozen weather-context candidate and write its Kaggle submission."""
import json
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from .pipeline import *
from .context import build_context, context_features, ContextPredictor

def build(spec):
    if spec['kind'] == 'cat':
        return CatBoostRegressor(iterations=spec['iterations'], depth=spec['depth'], learning_rate=0.035, loss_function='MAE', l2_leaf_reg=6, random_seed=2026, thread_count=4, verbose=False, allow_writing_files=False)
    return LGBMRegressor(n_estimators=spec['iterations'], num_leaves=spec.get('num_leaves', 31), min_child_samples=15, learning_rate=0.025, objective='regression_l1', reg_lambda=4, n_jobs=4, verbosity=-1, random_state=2026)

def main():
    config = json.loads((ROOT / 'configs/context.json').read_text())
    a = pd.read_csv(ROOT / 'data/train.csv')
    test = pd.read_csv(ROOT / 'data/test.csv')
    sample = pd.read_csv(ROOT / 'data/sample_submission.csv')
    folds = json.loads((ROOT / 'reports/folds.json').read_text())
    old = pd.read_csv(ROOT / 'reports/predictions.csv')
    context = build_context(a, test)
    x = context_features(a, context)
    y = a[TARGET].to_numpy()
    hold = np.array(folds['holdout_indices'])
    dev = np.array(folds['development_indices'])
    dev = dev[a.iloc[dev][OPEN].to_numpy() == 'Да']
    hp = config['base_weight'] * old.holdout_prediction.iloc[hold].to_numpy()
    for spec in config['models']:
        m = build(spec)
        m.fit(x.iloc[dev].to_numpy() if spec['kind'] == 'lgb' else x.iloc[dev], y[dev])
        hp += spec['weight'] * postprocess(m.predict(x.iloc[hold].to_numpy() if spec['kind'] == 'lgb' else x.iloc[hold]), a.iloc[hold])
    score = float(np.mean(abs(hp - y[hold])))
    print('Holdout MAE', score, flush=True)
    full = np.flatnonzero(a[OPEN].to_numpy() == 'Да')
    models = []
    for spec in config['models']:
        m = build(spec)
        m.fit(x.iloc[full].to_numpy() if spec['kind'] == 'lgb' else x.iloc[full], y[full])
        models.append(m)
    predictor = ContextPredictor(models, [s['weight'] for s in config['models']], context, load_predictor(), config['base_weight'])
    path = ROOT / 'models/context_pipeline.joblib'
    joblib.dump(predictor, path, compress=3)
    submission = make_submission(predictor, test, sample)
    repeated = make_submission(joblib.load(path), test, sample)
    np.testing.assert_allclose(submission[TARGET], repeated[TARGET], atol=1e-08, rtol=0)
    subset = test.iloc[[0, 29, 500]]
    np.testing.assert_allclose(predictor.predict(subset), predictor.predict(test)[[0, 29, 500]], atol=1e-08, rtol=0)
    submission.to_csv(ROOT / 'submissions/submission_context.csv', index=False)
    report = dict(config, holdout_mae=score, holdout_rows=len(hold), test_rows=len(test), known_weather_only=True, reference_features='Organizer train/test weather, with no targets or IDs', same_previously_published_holdout=True, serialization_max_difference=float(abs(submission[TARGET] - repeated[TARGET]).max()))
    (ROOT / 'reports/context_validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False), flush=True)
if __name__ == '__main__':
    main()
