"""Regression checks for target decoding and saved context model compatibility."""
import numpy as np
import pandas as pd
from src.pipeline import ROOT, OPEN, TARGET, load_predictor
from src.context import ContextPredictor


class ConstantModel:
    def __init__(self, value):
        self.value = value

    def predict(self, frame):
        return np.full(len(frame), self.value, dtype=float)


def test_target_is_decoded_before_blending_and_clipped_before_squaring():
    frame = pd.read_csv(ROOT / 'data/test.csv').head(3)
    frame[OPEN] = 'Да'
    context = load_predictor(ROOT / 'models/context_pipeline.joblib').context
    model = ContextPredictor([ConstantModel(2), ConstantModel(-1)], [.25, .25],
        context, ConstantModel(10), .5, [True, True])
    np.testing.assert_array_equal(model.predict(frame), np.full(3, 6.))


def test_previous_submission_remains_reproducible():
    frame = pd.read_csv(ROOT / 'data/test.csv')
    expected = pd.read_csv(ROOT / 'submissions/submission_context.csv')
    model = load_predictor(ROOT / 'models/context_pipeline.joblib')
    np.testing.assert_allclose(model.predict(frame), expected[TARGET], atol=1e-8, rtol=0)


def test_refined_csv_matches_batch_single_and_closed_hour_predictions():
    frame = pd.read_csv(ROOT / 'data/test.csv')
    expected = pd.read_csv(ROOT / 'submissions/submission_refined.csv')
    model = load_predictor(ROOT / 'models/refined_pipeline.joblib')
    np.testing.assert_allclose(model.predict(frame), expected[TARGET], atol=1e-8, rtol=0)
    indices = [1, 299, 1026]
    single = [model.predict(frame.iloc[[i]])[0] for i in indices]
    np.testing.assert_allclose(single, expected[TARGET].iloc[indices], atol=1e-8, rtol=0)
    closed = frame.head(3).copy()
    closed[OPEN] = 'Нет'
    np.testing.assert_array_equal(model.predict(closed), np.zeros(3))

def test_calibrated_predictor_loads_in_separate_cli_process(tmp_path):
    import subprocess
    import sys
    frame = pd.read_csv(ROOT / 'data/test.csv').head(4)
    expected = pd.read_csv(ROOT / 'submissions/submission_calibrated.csv').head(4)
    frame.to_csv(tmp_path / 'input.csv', index=False)
    subprocess.run([sys.executable, '-m', 'src.infer', '--model',
        str(ROOT / 'models/calibrated_pipeline.joblib'), '--input', str(tmp_path / 'input.csv'),
        '--output', str(tmp_path / 'output.csv')], cwd=ROOT, check=True, timeout=60)
    actual = pd.read_csv(tmp_path / 'output.csv')
    np.testing.assert_array_equal(actual.id, expected.id)
    np.testing.assert_allclose(actual[TARGET], expected[TARGET], atol=1e-8, rtol=0)

def test_power_target_is_decoded_before_ensemble_average():
    from src.target_models import PowerTargetRegressor
    frame = pd.read_csv(ROOT / 'data/test.csv').head(3)
    frame[OPEN] = 'Да'
    context = load_predictor(ROOT / 'models/context_pipeline.joblib').context
    decoded = PowerTargetRegressor(ConstantModel(3), .5)
    model = ContextPredictor([decoded], [.25], context, ConstantModel(10), .75)
    np.testing.assert_array_equal(model.predict(frame), np.full(3, 9.75))


def test_power_predictor_loads_in_separate_cli_process(tmp_path):
    import subprocess
    import sys
    frame = pd.read_csv(ROOT / 'data/test.csv').head(4)
    expected = pd.read_csv(ROOT / 'submissions/submission_power.csv').head(4)
    frame.to_csv(tmp_path / 'input.csv', index=False)
    subprocess.run([sys.executable, '-m', 'src.infer', '--model',
        str(ROOT / 'models/power_pipeline.joblib'), '--input', str(tmp_path / 'input.csv'),
        '--output', str(tmp_path / 'output.csv')], cwd=ROOT, check=True, timeout=60)
    actual = pd.read_csv(tmp_path / 'output.csv')
    np.testing.assert_array_equal(actual.id, expected.id)
    np.testing.assert_allclose(actual[TARGET], expected[TARGET], atol=1e-8, rtol=0)

def test_histogram_wrapper_preserves_missing_weather_semantics():
    from src.histogram_model import HistogramTargetModel
    class MissingAwareModel:
        def predict(self, matrix):
            assert np.isnan(matrix[0, 0])
            assert matrix[1, 0] == 1
            return np.full(len(matrix), 2.)
    model = HistogramTargetModel(MissingAwareModel())
    np.testing.assert_array_equal(model.predict(pd.DataFrame({'value': [-999., 1.]})), [4., 4.])


def test_histogram_predictor_loads_in_separate_cli_process(tmp_path):
    import subprocess
    import sys
    frame = pd.read_csv(ROOT / 'data/test.csv').head(4)
    expected = pd.read_csv(ROOT / 'submissions/submission_histogram.csv').head(4)
    frame.to_csv(tmp_path / 'input.csv', index=False)
    subprocess.run([sys.executable, '-m', 'src.infer', '--model',
        str(ROOT / 'models/histogram_pipeline.joblib'), '--input', str(tmp_path / 'input.csv'),
        '--output', str(tmp_path / 'output.csv')], cwd=ROOT, check=True, timeout=60)
    actual = pd.read_csv(tmp_path / 'output.csv')
    np.testing.assert_array_equal(actual.id, expected.id)
    np.testing.assert_allclose(actual[TARGET], expected[TARGET], atol=1e-8, rtol=0)

def test_hour_bias_handles_float_hours_closed_and_unknown_groups():
    from src.hour_bias_model import HourBiasPredictor
    from src.pipeline import HOUR, WEEKDAY, HOLIDAY
    frame = pd.read_csv(ROOT / 'data/test.csv').head(3).copy()
    frame[HOUR] = [8, 8.0, 99]
    frame[WEEKDAY] = 'Понедельник'
    frame[HOLIDAY] = 'Нет'
    frame[OPEN] = ['Да', 'Нет', 'Да']
    model = HourBiasPredictor(ConstantModel(100), 'hour_work', {'8_True': 10})
    np.testing.assert_array_equal(model.predict(frame), [110., 0., 100.])


def test_hour_bias_predictor_loads_in_separate_cli_process(tmp_path):
    import subprocess
    import sys
    frame = pd.read_csv(ROOT / 'data/test.csv').head(4)
    expected = pd.read_csv(ROOT / 'submissions/submission_hour_bias.csv').head(4)
    frame.to_csv(tmp_path / 'input.csv', index=False)
    subprocess.run([sys.executable, '-m', 'src.infer', '--model',
        str(ROOT / 'models/hour_bias_pipeline.joblib'), '--input', str(tmp_path / 'input.csv'),
        '--output', str(tmp_path / 'output.csv')], cwd=ROOT, check=True, timeout=60)
    actual = pd.read_csv(tmp_path / 'output.csv')
    np.testing.assert_array_equal(actual.id, expected.id)
    np.testing.assert_allclose(actual[TARGET], expected[TARGET], atol=1e-8, rtol=0)

def test_demand_bias_features_accept_float_hours_and_ignore_invalid_hours():
    from src.demand_bias_model import design
    from src.pipeline import HOUR, WEEKDAY, HOLIDAY
    frame = pd.read_csv(ROOT / 'data/test.csv').head(3).copy()
    frame[HOUR] = [8, 8.0, 99]
    frame[WEEKDAY] = 'Понедельник'
    frame[HOLIDAY] = 'Нет'
    x, valid = design(frame, np.array([100., 200., 300.]), 'three', 1)
    assert x.shape == (3, 144)
    np.testing.assert_array_equal(valid, [True, True, False])
    assert x[0, 24] == 1 and x[1, 24] == 1
    assert x[0, 96] == .1 and x[1, 96] == .2
    assert x[2].nnz == 0


def test_demand_bias_predictor_loads_in_separate_cli_process(tmp_path):
    import subprocess
    import sys
    frame = pd.read_csv(ROOT / 'data/test.csv').head(4)
    expected = pd.read_csv(ROOT / 'submissions/submission_demand_bias.csv').head(4)
    frame.to_csv(tmp_path / 'input.csv', index=False)
    subprocess.run([sys.executable, '-m', 'src.infer', '--model',
        str(ROOT / 'models/demand_bias_pipeline.joblib'), '--input', str(tmp_path / 'input.csv'),
        '--output', str(tmp_path / 'output.csv')], cwd=ROOT, check=True, timeout=60)
    actual = pd.read_csv(tmp_path / 'output.csv')
    np.testing.assert_array_equal(actual.id, expected.id)
    np.testing.assert_allclose(actual[TARGET], expected[TARGET], atol=1e-8, rtol=0)


def test_holdout_cache_requires_matching_fingerprint(tmp_path, monkeypatch):
    import json
    import pytest
    from types import SimpleNamespace
    from src import holdout
    reports = tmp_path / 'reports'
    reports.mkdir()
    (reports / 'histogram_validation.json').write_text(json.dumps({'holdout_mae': 0.}))
    monkeypatch.setattr(holdout, 'ROOT', tmp_path)
    monkeypatch.setattr(holdout, 'fingerprint', lambda: 'current')
    path = reports / 'context_histogram_holdout.npz'
    np.savez(path, prediction=[1., 2.], indices=[0, 1], fingerprint='current')
    a = pd.DataFrame({'Работа велопроката': ['Да'] * 3})
    y = np.array([1., 2., 3.])
    folds = {'holdout_indices': [0, 1], 'development_indices': [2]}
    np.testing.assert_array_equal(holdout.histogram_holdout(a, a, y, folds, None, None), [1., 2.])
    np.savez(path, prediction=[1., 2.], indices=[0, 1], fingerprint='stale')
    def recompute(*args, **kwargs):
        raise RuntimeError('training requested')
    monkeypatch.setattr(holdout, 'fit_model', recompute)
    configs = {'refined': {'base_weight': 1., 'models': [{'name': 'fake', 'iterations': 1}]},
               'calibrated': {}, 'power': {}, 'small_trees': {}, 'histogram': {}}
    previous = SimpleNamespace(holdout_prediction=pd.Series([1., 2., 3.]))
    with pytest.raises(RuntimeError, match='training requested'):
        holdout.histogram_holdout(a, a, y, folds, previous, configs)
