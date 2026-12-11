"""Cross-fitted weather-dependent residual calibration of the frozen ensemble."""
import argparse
import hashlib
import itertools
from scipy import sparse
from .pipeline import *
from .repaired_weather import build_reference, repair
from .demand_neighbors import daytype
from .demand_bias import fit_correction
from .histogram_variants import current_data
from .extended_ensemble import metrics
from .extended_holdout import extended_holdout, fingerprint


def signature():
    digest = hashlib.sha256(fingerprint().encode())
    for name in ['src/weather_correction.py', 'src/histogram_variants.py']:
        digest.update((ROOT/name).read_bytes())
    return digest.hexdigest()


def weather_design(frame, prediction, weather, mode, columns):
    fixed = repair(frame, weather)
    valid = frame[HOUR].between(0, 23).to_numpy()
    level = np.maximum(np.nan_to_num(prediction), 0)/1000
    wet = [fixed[RAIN].gt(0).to_numpy(dtype=float),
           np.log1p(fixed[RAIN].clip(lower=0).to_numpy()),
           fixed[SNOW].gt(0).to_numpy(dtype=float)]
    climate = [fixed[TEMP].to_numpy()/20, fixed[HUM].to_numpy()/100,
               fixed[SOLAR].to_numpy()/3, fixed[WIND].to_numpy()/5]
    features = wet if columns == 'wet' else climate if columns == 'climate' else wet+climate
    features = [np.nan_to_num(v) for v in features]
    if mode == 'global':
        x = sparse.csr_matrix(np.stack([v*valid for v in features]
            +[v*valid*level for v in features], axis=1))
    else:
        period = np.digitize(fixed[HOUR], [7, 10, 17])
        codes = period*3+daytype(frame)
        indicator = sparse.csr_matrix((valid.astype(float), (np.arange(len(frame)), codes)),
                                      shape=(len(frame), 12))
        x = sparse.hstack([indicator.multiply(v[:, None]) for v in features]
            +[indicator.multiply((v*level)[:, None]) for v in features], format='csr')
    return x, valid


class WeatherCorrectionPredictor:
    def __init__(self, base, correction, weather, mode, columns):
        self.base = base
        self.correction = correction
        self.weather = weather
        self.mode = mode
        self.columns = columns

    def predict(self, frame):
        p = self.base.predict(frame)
        x, _ = weather_design(frame, p, self.weather, self.mode, self.columns)
        return postprocess(p+self.correction.predict(x), frame)


def search(a, y, p, folds, weather):
    dev = np.asarray(folds['development_indices'])
    rows = []
    for mode, columns, alpha in itertools.product(['global', 'period'],
            ['wet', 'climate', 'both'], [.0005, .001, .0015, .002, .003, .006]):
        x, valid = weather_design(a, p, weather, mode, columns)
        q = np.full(len(a), np.nan)
        for fold in folds['folds']:
            va = np.asarray(fold['valid'])
            model = fit_correction(x, y, p, a, np.setdiff1d(dev, va), valid, alpha)
            q[va] = postprocess(p[va]+model.predict(x[va]), a.iloc[va])
        rows.append(dict(mode=mode, weather=columns, alpha=alpha, **metrics(q, a, y, folds)))
    rows.sort(key=lambda r:r['valid_hour_cv_mae'])
    cfg = dict(rows[0], grid_size=len(rows), previous_cv=metrics(p, a, y, folds),
               input_signature=signature(), target_local_mae=72.8, public_mae=None)
    (ROOT/'configs/weather_correction.json').write_text(json.dumps(cfg, indent=2)+'\n')
    (ROOT/'reports/weather_correction_selection.json').write_text(json.dumps(rows, indent=2)+'\n')
    print('Frozen selection', cfg, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--search', action='store_true')
    args = parser.parse_args()
    a = pd.read_csv(ROOT/'data/train.csv')
    test = pd.read_csv(ROOT/'data/test.csv')
    folds = json.loads((ROOT/'reports/folds.json').read_text())
    y = a[TARGET].to_numpy()
    _, _, p = current_data(a, y, folds)
    weather = build_reference(a, test)
    if args.search:
        search(a, y, p, folds, weather)
        return
    cfg = json.loads((ROOT/'configs/weather_correction.json').read_text())
    assert cfg['input_signature'] == signature(), 'Calibration inputs changed'
    dev, hold = np.asarray(folds['development_indices']), np.asarray(folds['holdout_indices'])
    x, valid = weather_design(a, p, weather, cfg['mode'], cfg['weather'])
    correction = fit_correction(x, y, p, a, dev, valid, cfg['alpha'])
    old, _ = extended_holdout(a, folds)
    hx, _ = weather_design(a.iloc[hold], old, weather, cfg['mode'], cfg['weather'])
    q = postprocess(old+correction.predict(hx), a.iloc[hold])
    scope = a.iloc[hold][HOUR].between(0, 23).to_numpy()
    score = float(np.mean(abs(q-y[hold])))
    clean = float(np.mean(abs(q[scope]-y[hold][scope])))
    previous = float(np.mean(abs(old-y[hold])))
    previous_clean = float(np.mean(abs(old[scope]-y[hold][scope])))
    report = dict(cfg, holdout_mae=score, previous_holdout_mae=previous,
        valid_hour_holdout_mae=clean, previous_valid_hour_holdout_mae=previous_clean,
        same_previously_published_holdout=True, holdout_rows=len(hold), test_rows=len(test),
        accepted=score < previous and clean < previous_clean, target_reached=score <= 72.8,
        coefficient_count=len(correction.coef_), nonzero_coefficients=int(np.count_nonzero(correction.coef_)))
    print('Frozen holdout result', score, 'previous', previous, flush=True)
    if report['accepted']:
        # Use the package class rather than __main__ when launched with -m.
        from .weather_correction import WeatherCorrectionPredictor as PortablePredictor
        model = PortablePredictor(load_predictor(ROOT/'models/extended_ensemble_pipeline.joblib'),
                                  correction, weather, cfg['mode'], cfg['weather'])
        path = ROOT/'models/weather_correction_pipeline.joblib'
        joblib.dump(model, path, compress=('xz', 3))
        sample = pd.read_csv(ROOT/'data/sample_submission.csv')
        submission = make_submission(model, test, sample)
        repeated = make_submission(joblib.load(path), test, sample)
        np.testing.assert_allclose(submission[TARGET], repeated[TARGET], rtol=0, atol=1e-8)
        submission.to_csv(ROOT/'submissions/submission_weather_correction.csv', index=False)
        report['serialization_max_difference'] = float(abs(submission[TARGET]-repeated[TARGET]).max())
    (ROOT/'reports/weather_correction_validation.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
