import json
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest
from src.pipeline import *

@pytest.fixture(scope='module')
def test_data():return pd.read_csv(ROOT/'data/test.csv')

def test_unit_recovery_and_flags(test_data):
    row=test_data.head(2).copy();expected=features(row,'clean')
    row.loc[row.index[0],TEMP]=999.;row.loc[row.index[1],WIND]=-5
    got=features(row,'clean')
    np.testing.assert_allclose(got[[TEMP,WIND]],expected[[TEMP,WIND]],atol=1e-10)
    short=test_data.head(2).drop(columns=[KELVIN,KMH])
    restored=validate_input(short)
    np.testing.assert_allclose(restored[KELVIN],short[TEMP]+273.15)
    np.testing.assert_allclose(restored[KMH],short[WIND]*3.6)
    wrong=test_data.head(2).copy();wrong[KELVIN]+=2
    with pytest.raises(ValueError,match='не согласованы'):validate_input(wrong)

def test_submission_and_saved_reproduction(test_data):
    sample=pd.read_csv(ROOT/'data/sample_submission.csv');sub=pd.read_csv(ROOT/'submissions/submission.csv')
    check_submission(sub,test_data,sample)
    repeated=make_submission(load_predictor(),test_data,sample)
    np.testing.assert_allclose(sub[TARGET],repeated[TARGET],rtol=0,atol=1e-9)
    # Predictions must follow the template even if the input rows are shuffled.
    shuffled=make_submission(load_predictor(),test_data.sample(frac=1,random_state=10),sample)
    np.testing.assert_allclose(sub[TARGET],shuffled[TARGET],rtol=0,atol=1e-9)

def test_invalid_batch_messages(test_data):
    with pytest.raises(ValueError,match='Не хватает'):validate_input(test_data.drop(columns=DAY))
    invalid=test_data.head(1).copy();invalid[HOUR]=99
    with pytest.raises(ValueError,match='строки 1'):validate_input(invalid)
    invalid=test_data.head(1).copy();invalid[HUM]=np.nan
    with pytest.raises(ValueError,match='Влажность'):validate_input(invalid)
    with pytest.raises(ValueError,match='уникальными'):validate_input(pd.concat([test_data.head(1)]*2))

def test_no_day_leakage():
    train=pd.read_csv(ROOT/'data/train.csv');f=json.loads((ROOT/'reports/folds.json').read_text());seen=[]
    dev=f['development_indices'];hold=f['holdout_indices']
    assert not set(train.iloc[dev][DAY]) & set(train.iloc[hold][DAY])
    for fold in f['folds']:
        tr,va=fold['train'],fold['valid'];seen+=va
        assert not set(train.iloc[tr][DAY]) & set(train.iloc[va][DAY])
        assert not (set(tr)|set(va)) & set(hold)
    assert sorted(seen)==sorted(dev)

def test_cli_service_parity(test_data,tmp_path):
    data=test_data.head(5);data.to_csv(tmp_path/'input.csv',index=False)
    subprocess.run([sys.executable,'-m','src.infer','--input',str(tmp_path/'input.csv'),'--output',str(tmp_path/'output.csv')],cwd=ROOT,check=True)
    cli=pd.read_csv(tmp_path/'output.csv');service=predict_frame(data)
    np.testing.assert_allclose(cli[TARGET],service[TARGET],rtol=0,atol=1e-9)

def test_closed_rule(test_data):
    data=test_data.head(3).copy();data[OPEN]='Нет'
    assert np.array_equal(load_predictor().predict(data),np.zeros(3))
