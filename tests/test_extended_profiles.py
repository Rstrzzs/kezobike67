"""Validate target isolation and exported weather-analog inference."""
import json
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest
from src.pipeline import ROOT, DAY, HOUR, TARGET, OPEN, WEEKDAY, HOLIDAY
from src.context import build_context
from src.repaired_weather import build_reference, repair
from src.demand_neighbors import reference
from src.extended_profiles import fit_daily, analog_features, extended_matrix, ExtendedCandidate


@pytest.fixture(scope='module')
def state():
    train = pd.read_csv(ROOT/'data/train.csv')
    test = pd.read_csv(ROOT/'data/test.csv')
    fold = json.loads((ROOT/'reports/folds.json').read_text())['folds'][0]
    source = train.iloc[fold['train'][:600]]
    query = train.iloc[fold['valid'][:270]].copy()
    context = build_context(train, test)
    weather = build_reference(train, test)
    observed = reference(source, weather)
    base, daily = fit_daily(source, context, weather)
    return query, context, weather, observed, base, daily


def test_held_out_targets_are_absent_and_never_read_by_features(state):
    query, context, weather, observed, base, daily = state
    assert not set(query[DAY]) & set(observed[DAY])
    assert not set(query[DAY]) & set(daily[DAY])
    changed = query.head(8).copy()
    changed[TARGET] = 1e12
    for kind in ['analog', 'normalized', 'histogram']:
        expected = extended_matrix(kind, query.head(8), context, weather, observed, base, daily)
        actual = extended_matrix(kind, changed, context, weather, observed, base, daily)
        pd.testing.assert_frame_equal(actual, expected)


def test_weather_analogs_exclude_all_targets_from_the_query_day(state):
    query, _, weather, _, _, _ = state
    source = pd.concat([query.iloc[[0]]]*3, ignore_index=True)
    source[DAY] = [10, 11, 12]
    source[HOUR] = 8
    source[WEEKDAY] = 'Вторник'
    source[HOLIDAY] = 'Нет'
    source[OPEN] = 'Да'
    source[TARGET] = [100, 200, 300]
    q = repair(source.iloc[[1]], weather)
    before = analog_features(q, reference(source, weather))
    source.loc[1, TARGET] = 1e12
    after = analog_features(q, reference(source, weather))
    pd.testing.assert_frame_equal(before, after)
    assert 10 <= before['analog_type_3_mean'].iloc[0] <= np.sqrt(300)


class MatrixProbe:
    def predict(self, matrix):
        assert len(matrix) <= 256
        return 2 + np.nan_to_num(matrix).sum(axis=1)*1e-5


def test_extended_inference_is_bounded_batch_invariant_and_closed_zero(state):
    query, context, weather, observed, base, daily = state
    frame = query.copy()
    frame.loc[frame.index[::5], OPEN] = 'Нет'
    model = ExtendedCandidate(MatrixProbe(), 'histogram', context, weather, observed, base, daily)
    batch = model.predict(frame)
    indices = [0, 17, 256, 269]
    single = [model.predict(frame.iloc[[i]])[0] for i in indices]
    np.testing.assert_allclose(single, batch[indices], rtol=0, atol=1e-8)
    assert np.isfinite(batch).all() and (batch >= 0).all()
    np.testing.assert_array_equal(batch[frame[OPEN].eq('Нет')], 0)


def test_extended_csv_reproduces_in_fresh_cli(tmp_path):
    expected = pd.read_csv(ROOT/'submissions/submission_extended_ensemble.csv')
    subprocess.run([sys.executable, '-m', 'src.infer', '--model',
        str(ROOT/'models/extended_ensemble_pipeline.joblib'), '--input', str(ROOT/'data/test.csv'),
        '--template', str(ROOT/'data/sample_submission.csv'), '--output', str(tmp_path/'result.csv')],
        cwd=ROOT, check=True, timeout=180)
    actual = pd.read_csv(tmp_path/'result.csv')
    np.testing.assert_array_equal(actual.id, expected.id)
    np.testing.assert_allclose(actual[TARGET], expected[TARGET], rtol=0, atol=1e-8)
