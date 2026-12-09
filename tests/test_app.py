import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from src.pipeline import ROOT,TARGET,predict_frame

def test_app_form_and_all_sections():
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=30).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    value=app.session_state['hour_result']
    expected=predict_frame(pd.DataFrame([app.session_state['scenario']]))[TARGET].iloc[0]
    assert np.isclose(value,expected,rtol=0,atol=1e-10)
    for name in ['Сценарии','Пакетный прогноз','Качество модели','Рекомендации оператору']:
        app.radio[0].set_value(name).run()
        assert not app.exception, name
    # All user-selected temperature values accepted by the main form also work in scenarios.
    app.session_state['scenario']={**app.session_state['scenario'],'Температура воздуха, °C':55.0}
    app.radio[0].set_value('Сценарии').run()
    assert not app.exception
