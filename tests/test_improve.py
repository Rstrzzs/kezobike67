"""Guardrails for the new inference path and the development-only selection."""
import numpy as np
import pandas as pd
from src.pipeline import ROOT, TARGET, features, load_predictor
from src.improve import select_blend


def test_blend_selection_never_reads_holdout_labels():
    predictions=[np.array([10.,20.,500.]),np.array([20.,10.,0.])]
    y=np.array([10.,20.,0.])
    before=select_blend(predictions,y,[0,1])
    y[2]=100000.
    assert select_blend(predictions,y,[0,1])==before
    assert before[0][1]==[1.,0.]


def test_new_features_ignore_target_and_id():
    a=pd.read_csv(ROOT/'data/test.csv').head(40)
    expected=features(a,'demand_v2')
    a[TARGET]=np.arange(len(a))*12345
    a['id']=np.arange(len(a))*-90
    pd.testing.assert_frame_equal(features(a,'demand_v2'),expected)


def test_saved_model_single_row_batch_and_chunk_parity():
    # Serving one hour and a CSV must use the same fitted imputers and splines.
    a=pd.read_csv(ROOT/'data/test.csv').head(1030)
    model=load_predictor()
    batch=model.predict(a)
    indices=[0,5,39,1025]
    single=np.array([model.predict(a.iloc[[i]])[0] for i in indices])
    np.testing.assert_allclose(single,batch[indices],rtol=0,atol=1e-8)
    shuffled=a.iloc[::-1]
    np.testing.assert_allclose(model.predict(shuffled)[::-1],batch,rtol=0,atol=1e-8)
