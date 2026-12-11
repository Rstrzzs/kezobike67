"""Keep calendar/visibility context independent of targets and batch size."""
import json
import numpy as np
import pandas as pd
import pytest
from src.pipeline import ROOT, DAY, HOUR, TARGET, OPEN, RAIN, SNOW
from src.context import build_context
from src.repaired_weather import build_reference
from src.demand_neighbors import reference
from src.extended_profiles import fit_daily
from src.calendar_context import build_auxiliary, calendar_matrix, CalendarCandidate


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
    auxiliary = build_auxiliary(train, test, weather)
    return train, test, query, context, weather, observed, base, daily, auxiliary


def test_calendar_context_and_query_features_do_not_read_targets(state):
    train, test, query, context, weather, observed, base, daily, auxiliary = state
    changed = train.copy()
    changed[TARGET] = np.arange(len(changed))*1e9
    pd.testing.assert_frame_equal(build_auxiliary(changed, test, weather), auxiliary)
    assert not set(query[DAY]) & set(observed[DAY])
    assert not set(query[DAY]) & set(daily[DAY])
    altered_query = query.head(8).copy()
    altered_query[TARGET] = -1e12
    expected = calendar_matrix(query.head(8), context, weather, observed, base, daily, auxiliary)
    actual = calendar_matrix(altered_query, context, weather, observed, base, daily, auxiliary)
    pd.testing.assert_frame_equal(expected, actual)


class MatrixProbe:
    def predict(self, matrix):
        assert len(matrix) <= 256
        return 2+np.nan_to_num(matrix).sum(axis=1)*1e-5


def test_calendar_candidate_bounds_batches_and_preserves_closed_zero(state):
    _, _, query, context, weather, observed, base, daily, auxiliary = state
    frame = query.copy()
    frame.loc[frame.index[::5], OPEN] = 'Нет'
    model = CalendarCandidate(MatrixProbe(), context, weather, observed, base, daily, auxiliary)
    batch = model.predict(frame)
    indices = [0, 17, 256, 269]
    singles = [model.predict(frame.iloc[[i]])[0] for i in indices]
    np.testing.assert_allclose(singles, batch[indices], rtol=0, atol=1e-8)
    assert np.isfinite(batch).all() and (batch >= 0).all()
    np.testing.assert_array_equal(batch[frame[OPEN].eq('Нет')], 0)


def test_weather_correction_ignores_unknown_hours_and_keeps_closed_zero(state):
    from src.weather_correction import WeatherCorrectionPredictor
    _, _, query, _, weather, _, _, _, _ = state
    frame = query.head(3).reset_index(drop=True).copy()
    frame[OPEN] = 'Да'
    wet = weather.copy()
    for _, row in frame.iterrows():
        wet.loc[(row[DAY], row[HOUR]), RAIN] = 1.
        wet.loc[(row[DAY], row[HOUR]), SNOW] = 0.
    frame.loc[0, HOUR] = 99
    frame.loc[1, OPEN] = 'Нет'
    class Base:
        def predict(self, frame):
            return np.full(len(frame), 100.)
    class Correction:
        def predict(self, matrix):
            return np.asarray(matrix.sum(axis=1)).ravel()
    model = WeatherCorrectionPredictor(Base(), Correction(), wet, 'global', 'wet')
    p = model.predict(frame)
    assert p[0] == 100.
    assert p[1] == 0.
    assert np.isfinite(p).all() and p[2] > 100.
