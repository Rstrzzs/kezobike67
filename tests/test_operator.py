import json
import numpy as np
import pandas as pd
import pytest
from src.operator import recommend
from src.pipeline import ROOT,DAY,HOUR,OPEN,TARGET,predict_frame,load_predictor

@pytest.fixture
def day():return pd.DataFrame(json.loads((ROOT/'configs/example_day.json').read_text()))

class HourPredictor:
    def predict(self,x):return np.where(x[OPEN]=='Нет',0,x[HOUR]*10.)

class FlatPredictor:
    def predict(self,x):return np.where(x[OPEN]=='Нет',0,100.)

def test_rankings_ignore_closed_hours_and_explain_median(day):
    day[OPEN]='Да';day.loc[day[HOUR]==23,OPEN]='Нет'
    rows,summaries=recommend(day.sample(frac=1,random_state=2026),HourPredictor())
    s=summaries[0]
    assert s['hours']==24 and s['closed_hours']==1
    assert [v['hour'] for v in s['peaks']]==[22,21,20]
    assert [v['hour'] for v in s['maintenance']]==[0,1,2]
    assert all(v['prediction']>s['median'] for v in s['peaks'])
    assert all(v['prediction']<s['median'] for v in s['maintenance'])
    assert rows[HOUR].tolist()==list(range(24))

def test_flat_or_closed_day_has_no_fabricated_peak(day):
    day[OPEN]='Да';_,summaries=recommend(day,FlatPredictor())
    assert summaries[0]['peaks']==[] and summaries[0]['maintenance']==[]
    day[OPEN]='Нет';rows,summaries=recommend(day,FlatPredictor())
    assert summaries[0]['open_hours']==0 and summaries[0]['median'] is None
    assert summaries[0]['peaks']==[] and summaries[0]['maintenance']==[]
    assert (rows[TARGET]==0).all()

def test_missing_hours_not_invented_and_duplicate_keys_rejected(day):
    subset=day[day[HOUR].isin([2,5,20])]
    rows,summaries=recommend(subset,HourPredictor())
    assert len(rows)==3 and summaries[0]['hours']==3
    assert set(rows[HOUR])=={2,5,20}
    duplicate=day.head(1).copy();duplicate['id']=int(day.id.max())+1
    with pytest.raises(ValueError,match='день–час'):recommend(pd.concat([day,duplicate]),HourPredictor())

def test_real_operator_predictions_equal_shared_pipeline(day):
    model=load_predictor();rows,_=recommend(day,model)
    expected=predict_frame(day,model).set_index('id')[TARGET]
    np.testing.assert_allclose(rows[TARGET],rows.id.map(expected),rtol=0,atol=1e-10)
