"""Reproduce the MAE improvement on the original day folds, then refit for serving.

Selection uses development OOF only. The original, previously published holdout
is evaluated after freezing the ensemble; it is not a new blind test.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse
import hashlib
import itertools
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from .pipeline import ROOT, DAY, HOUR, TARGET, SEASON, OPEN, RAIN, features, postprocess, Predictor, make_submission, load_predictor
from .train import fit, prediction


def select_blend(oofs, y, indices, step=.25):
    """Small fixed simplex grid; no validation-target fitting or post-hoc calibration."""
    units = round(1/step)
    if not np.isclose(units*step,1):
        raise ValueError('weight_step must divide 1')
    choices = []
    for counts in itertools.product(range(units+1), repeat=len(oofs)):
        if sum(counts) != units:
            continue
        weights = np.array(counts, dtype=float)/units
        p = sum(w*o for w,o in zip(weights,oofs))
        choices.append((float(mean_absolute_error(y[indices],p[indices])),weights.tolist()))
    return sorted(choices, key=lambda row:row[0])


def check_folds(a, manifest):
    dev, hold = manifest['development_indices'], manifest['holdout_indices']
    assert sorted(dev+hold) == list(range(len(a)))
    assert not set(a.iloc[dev][DAY]) & set(a.iloc[hold][DAY])
    seen = []
    for fold in manifest['folds']:
        tr, va = fold['train'], fold['valid']
        assert not set(a.iloc[tr][DAY]) & set(a.iloc[va][DAY])
        assert not (set(tr)|set(va)) & set(hold)
        seen.extend(va)
    assert sorted(seen) == sorted(dev)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default=str(ROOT/'configs/improve.json'))
    args=parser.parse_args()
    config=json.loads(open(args.config).read())
    r=ROOT/'reports'
    manifest=json.loads((r/'folds.json').read_text())
    assert config['seed']==manifest['seed']
    a=pd.read_csv(ROOT/'data/train.csv');y=a[TARGET].to_numpy()
    check_folds(a,manifest)
    dev,hold=manifest['development_indices'],manifest['holdout_indices']
    records=[];oofs=[];iters={};specs=config['candidates']
    for spec in specs:
        start=time.perf_counter();x=features(a,spec['features']);oof=np.full(len(a),np.nan);scores=[];ns=[]
        for i,fold in enumerate(manifest['folds']):
            tr,va=fold['train'],fold['valid']
            model,n=fit(spec,x.iloc[tr],y[tr],x.iloc[va],y[va])
            p=postprocess(prediction(model,spec,x.iloc[va]),a.iloc[va])
            oof[va]=p;ns.append(n);scores.append(float(mean_absolute_error(y[va],p)))
            print(spec['name'],i+1,round(scores[-1],4),n,flush=True)
        iters[spec['name']]=int(np.median(ns));oofs.append(oof)
        records.append(dict(name=spec['name'],kind=spec['kind'],features=spec['features'],fold_mae=scores,
            cv_mae=float(mean_absolute_error(y[dev],oof[dev])),std_mae=float(np.std(scores)),
            seconds=time.perf_counter()-start,iterations=ns,parameters=spec))
    grid=select_blend(oofs,y,dev,config['weight_step'])
    weights=grid[0][1]
    chosen_oof=sum(w*p for w,p in zip(weights,oofs))
    chosen=[(s,w) for s,w in zip(specs,weights) if w>0]
    folds=[float(mean_absolute_error(y[f['valid']],chosen_oof[f['valid']])) for f in manifest['folds']]
    # Freeze all configuration choices before looking at holdout labels.
    selection=dict(selected=[s['name'] for s,w in chosen],weights=[w for s,w in chosen],
        iterations=iters,cv_mae=grid[0][0],fold_mae=folds,grid=grid)
    (r/'improvement_selection.json').write_text(json.dumps(selection,indent=2))
    print('Frozen selection:',json.dumps(selection),flush=True)
    hold_pred=np.zeros(len(hold));columns=[];models=[];chosen_specs=[s for s,w in chosen]
    for spec,w in chosen:
        x=features(a,spec['features']);columns.append(list(x))
        model,_=fit(spec,x.iloc[dev],y[dev],iterations=iters[spec['name']])
        hold_pred+=w*prediction(model,spec,x.iloc[hold])
    hold_pred=postprocess(hold_pred,a.iloc[hold])
    score=float(mean_absolute_error(y[hold],hold_pred))
    print('Final holdout:',score,flush=True)
    for spec,w in chosen:
        x=features(a,spec['features'])
        model,_=fit(spec,x,y,iterations=iters[spec['name']]);models.append(model)
    predictor=Predictor(models,chosen_specs,[w for s,w in chosen],columns)
    test=pd.read_csv(ROOT/'data/test.csv');sample=pd.read_csv(ROOT/'data/sample_submission.csv')
    joblib.dump(predictor,ROOT/'models/pipeline.joblib',compress=3)
    submission=make_submission(predictor,test,sample)
    repeated=make_submission(load_predictor(),test,sample)
    np.testing.assert_allclose(submission[TARGET],repeated[TARGET],rtol=0,atol=1e-10)
    submission.to_csv(ROOT/'submissions/submission.csv',index=False)
    before_path=r/'validation_before_improvement.json'
    if not before_path.exists():
        before_path.write_bytes((r/'validation.json').read_bytes())
    before=json.loads(before_path.read_text())
    val=dict(seed=config['seed'],scheme=before['scheme'],development_days=248,holdout_days=62,holdout_rows=len(hold),
        selected=selection['selected'],weights=selection['weights'],specs=chosen_specs,iterations={s['name']:iters[s['name']] for s,w in chosen},
        cv_mae=selection['cv_mae'],fold_mae=folds,holdout_mae=score,holdout_rounded_mae=float(mean_absolute_error(y[hold],np.round(hold_pred))),
        ensemble={'accepted':len(chosen)>1,'selection':'fixed 0.25 simplex grid on development OOF only','grid_size':len(grid)},
        closed_zero=True,feature_columns=columns,training_rows=len(a),test_rows=len(test),reproduction_max_abs_diff=float(abs(submission[TARGET]-repeated[TARGET]).max()),
        improvement={'before_cv_mae':before['cv_mae'],'before_holdout_mae':before['holdout_mae'],'target_mae':60,'target_reached':bool(score<=70),
            'note':'Same previously published holdout, not a new blind test; all new configuration selection used development folds only.',
            'train_sha256':hashlib.sha256((ROOT/'data/train.csv').read_bytes()).hexdigest()})
    for path in [r/'validation.json',ROOT/'models/config.json']:
        path.write_text(json.dumps(val,ensure_ascii=False,indent=2))
    old=r/'experiments_before_improvement.json'
    if not old.exists():old.write_bytes((r/'experiments.json').read_bytes())
    records = json.loads(old.read_text()) + records
    (r/'experiments.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
    table=pd.DataFrame(records);table['parameters']=table.parameters.map(json.dumps);table.to_csv(r/'experiments.csv',index=False)
    out=a[['id',DAY,HOUR,SEASON,OPEN,RAIN,TARGET]].copy();out['oof_prediction']=chosen_oof
    out['holdout_prediction']=np.nan;out.loc[hold,'holdout_prediction']=hold_pred
    out['partition']=np.where(np.isin(np.arange(len(a)),dev),'development','holdout')
    for spec,p in zip(specs,oofs):out['oof_'+spec['name']]=p
    out.to_csv(r/'predictions.csv',index=False)
    print(json.dumps({k:val[k] for k in ['selected','weights','cv_mae','holdout_mae','improvement']},ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
