"""Check label isolation, temporal exclusion, and bounded batch inference."""
import numpy as np
import pandas as pd
import pytest
from src.pipeline import ROOT, DAY, HOUR, TARGET, OPEN, WEEKDAY, HOLIDAY
from src.repaired_weather import build_reference, repair
from src.demand_neighbors import reference, neighbor_features
from src.context import build_context
from src.profile_models import ProfileCandidate, ProfileBlendPredictor


@pytest.fixture(scope='module')
def data():
    train = pd.read_csv(ROOT/'data/train.csv')
    test = pd.read_csv(ROOT/'data/test.csv')
    return train, test, build_reference(train, test), build_context(train, test)


def test_weather_reconstruction_does_not_read_labels(data):
    train, test, weather, _ = data
    changed = train.copy()
    changed[TARGET] = np.arange(len(changed)) * 100000
    pd.testing.assert_frame_equal(weather, build_reference(changed, test))
    damaged = ~train[HOUR].between(0, 23)
    fixed = repair(train, weather)
    assert fixed.loc[damaged, HOUR].between(0, 23).all()
    np.testing.assert_array_equal(fixed[TARGET], train[TARGET])


def test_neighbor_features_exclude_own_day_and_query_labels(data):
    _, test, weather, _ = data
    source = pd.concat([test.iloc[[0]]]*3, ignore_index=True)
    source[DAY] = [10, 11, 12]
    source[HOUR] = 8
    source[WEEKDAY] = 'Вторник'
    source[HOLIDAY] = 'Нет'
    source[OPEN] = 'Да'
    source[TARGET] = [100, 200, 300]
    query = source.iloc[[1]].copy()
    before = neighbor_features(query, reference(source, weather))
    source.loc[1, TARGET] = 1e12
    query[TARGET] = -1e12
    after = neighbor_features(query, reference(source, weather))
    pd.testing.assert_frame_equal(before, after)
    assert before['neighbor_any_-1_'+TARGET].iloc[0] == 10
    assert before['neighbor_any_1_'+TARGET].iloc[0] == np.sqrt(300)


def test_validation_day_labels_are_absent_from_fitting_reference(data):
    train, test, weather, _ = data
    folds = __import__('json').loads((ROOT/'reports/folds.json').read_text())
    for fold in folds['folds']:
        observed = reference(train.iloc[fold['train']], weather)
        assert not set(observed[DAY]) & set(train.iloc[fold['valid']][DAY])
        assert not set(observed[DAY]) & set(test[DAY])


class HourRootModel:
    def predict(self, matrix):
        # Hour is a real feature; output includes negative roots to exercise decoding.
        return matrix[:, 1] - 3


class ConstantBase:
    def predict(self, frame):
        return np.full(len(frame), 10.)


def test_profiles_are_batch_invariant_and_respect_closed_hours(data):
    train, test, weather, context = data
    observed = reference(train, weather)
    frame = test.head(270).copy()
    frame.loc[frame.index[::5], OPEN] = 'Нет'
    candidate = ProfileCandidate(HourRootModel(), 'neighbor', context, weather, observed)
    batch = candidate.predict(frame)
    singles = np.array([candidate.predict(frame.iloc[[i]])[0] for i in [0, 17, 256, 269]])
    np.testing.assert_array_equal(singles, batch[[0, 17, 256, 269]])
    assert np.isfinite(batch).all() and (batch >= 0).all()
    np.testing.assert_array_equal(batch[frame[OPEN].eq('Нет')], 0)
    blend = ProfileBlendPredictor(ConstantBase(), [candidate], [.25])
    expected = 7.5 + .25*batch
    expected[frame[OPEN].eq('Нет')] = 0
    np.testing.assert_array_equal(blend.predict(frame), expected)


def test_invalid_ensemble_weights_are_rejected():
    with pytest.raises(ValueError):
        ProfileBlendPredictor(ConstantBase(), [], [.5])
    with pytest.raises(ValueError):
        ProfileBlendPredictor(ConstantBase(), [ConstantBase()], [1.1])


def test_exported_profile_submission_reproduces_in_fresh_cli(tmp_path):
    import subprocess
    import sys
    expected = pd.read_csv(ROOT/'submissions/submission_profile_ensemble.csv')
    subprocess.run([sys.executable, '-m', 'src.infer', '--model',
        str(ROOT/'models/profile_ensemble_pipeline.joblib'), '--input', str(ROOT/'data/test.csv'),
        '--template', str(ROOT/'data/sample_submission.csv'), '--output', str(tmp_path/'result.csv')],
        cwd=ROOT, check=True, timeout=180)
    actual = pd.read_csv(tmp_path/'result.csv')
    np.testing.assert_array_equal(actual.id, expected.id)
    np.testing.assert_allclose(actual[TARGET], expected[TARGET], rtol=0, atol=1e-8)
