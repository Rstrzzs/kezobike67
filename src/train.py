"""Bounded model search on development days; one untouched final holdout."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse
import importlib.metadata
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit,KFold
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import ExtraTreesRegressor
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor,early_stopping,log_evaluation
from .pipeline import *
from .baseline import MedianModel

def build(spec,iterations=None):
    if spec['kind']=='cat':
        return CatBoostRegressor(iterations=iterations or spec.get('max_iterations',2400),depth=spec['depth'],learning_rate=spec.get('learning_rate',.04),loss_function=spec['loss'],eval_metric='MAE',random_seed=2026,thread_count=spec.get('thread_count',4),l2_leaf_reg=spec.get('l2_leaf_reg',5),verbose=False,allow_writing_files=False)
    if spec['kind']=='lgb':
        return LGBMRegressor(n_estimators=iterations or spec.get('max_iterations',2400),objective=spec['loss'],learning_rate=spec.get('learning_rate',.035),num_leaves=spec['leaves'],min_child_samples=spec.get('min_child_samples',25),reg_lambda=spec.get('reg_lambda',3),colsample_bytree=spec.get('colsample_bytree',.9),random_state=2026,n_jobs=4,verbosity=-1,deterministic=True,force_col_wise=True)
    return ExtraTreesRegressor(n_estimators=350,min_samples_leaf=2,max_features=.9,n_jobs=4,random_state=2026)

def fit(spec,train,y,valid=None,yvalid=None,iterations=None):
    if spec.get('open_only'):
        keep = np.asarray(train[OPEN] == 1)
        train, y = train.iloc[np.flatnonzero(keep)], np.asarray(y)[keep]
    if spec['kind'] == 'smoothcat':
        from .smooth import SmoothResidual
        model = SmoothResidual(iterations or 7000, spec.get('thread_count',2))
        model.fit(train, y, valid, yvalid)
        return model, int(model.tree_count_)
    model=build(spec,iterations)
    yy=np.log1p(y) if spec.get('log_target') else y
    yv=np.log1p(yvalid) if spec.get('log_target') and yvalid is not None else yvalid
    if valid is not None and spec['kind']=='cat':
        model.fit(train,yy,eval_set=(valid,yv),early_stopping_rounds=spec.get('patience',160))
    elif valid is not None and spec['kind']=='lgb':
        # log target candidates use CatBoost only; all selection uses original-scale MAE.
        model.fit(train.to_numpy(),yy,eval_set=[(valid.to_numpy(),yv)],eval_metric='mae',callbacks=[early_stopping(spec.get('patience',160),first_metric_only=True,verbose=False),log_evaluation(0)])
    elif spec['kind']=='lgb':model.fit(train.to_numpy(),yy)
    else: model.fit(train,yy)
    best=model.tree_count_ if spec['kind']=='cat' else (model.best_iteration_ if spec['kind']=='lgb' and valid is not None else 350)
    return model,int(best)

def prediction(model,spec,x):
    p=model.predict(x.to_numpy() if spec['kind']=='lgb' else x)
    return np.expm1(p) if spec.get('log_target') else p

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',default=str(ROOT/'configs/search.json'));args=parser.parse_args()
    config=json.loads(Path(args.config).read_text());seed=config['seed']
    a=pd.read_csv(ROOT/'data/train.csv');test=pd.read_csv(ROOT/'data/test.csv');sample=pd.read_csv(ROOT/'data/sample_submission.csv');y=a[TARGET].to_numpy()
    dev,hold=next(GroupShuffleSplit(n_splits=1,test_size=config['holdout_fraction'],random_state=seed).split(a,groups=a[DAY]))
    days=np.sort(a.iloc[dev][DAY].unique());folds=[]
    for ti,vi in KFold(config['development_folds'],shuffle=True,random_state=seed).split(days):
        tr=np.flatnonzero(a[DAY].isin(days[ti]));va=np.flatnonzero(a[DAY].isin(days[vi]));folds.append((tr,va))
    fold_manifest={'seed':seed,'development_indices':dev.tolist(),'holdout_indices':hold.tolist(),'folds':[{'train':tr.tolist(),'valid':va.tolist()} for tr,va in folds]}
    (ROOT/'reports/folds.json').write_text(json.dumps(fold_manifest))
    records=[];oofs={};best_iters={};specs={}
    for grouped in [False,True]:
        name='group_median' if grouped else 'median';oof=np.full(len(a),np.nan);scores=[];start=time.perf_counter()
        for tr,va in folds:
            m=MedianModel(grouped).fit(a.iloc[tr],y[tr]);p=postprocess(m.predict(a.iloc[va]),a.iloc[va]);oof[va]=p;scores.append(mean_absolute_error(y[va],p))
        records.append({'name':name,'kind':'baseline','features':'hour_season_open' if grouped else 'none','fold_mae':scores,'cv_mae':mean_absolute_error(y[dev],oof[dev]),'std_mae':float(np.std(scores)),'seconds':time.perf_counter()-start,'parameters':{}});oofs[name]=oof
    for spec in config['candidates']:
        start=time.perf_counter();x=features(a,spec['features'],spec.get('include_id',False));oof=np.full(len(a),np.nan);scores=[];iters=[];raw_oof=np.full(len(a),np.nan)
        for i,(tr,va) in enumerate(folds):
            m,n=fit(spec,x.iloc[tr],y[tr],x.iloc[va],y[va]);p=prediction(m,spec,x.iloc[va]);raw_oof[va]=np.maximum(p,0);p=postprocess(p,a.iloc[va]);oof[va]=p;scores.append(float(mean_absolute_error(y[va],p)));iters.append(n)
            print(spec['name'],'fold',i+1,round(scores[-1],3),'iterations',n,flush=True)
        record={'name':spec['name'],'kind':spec['kind'],'features':spec['features'],'fold_mae':scores,'cv_mae':float(mean_absolute_error(y[dev],oof[dev])),'std_mae':float(np.std(scores)),'seconds':time.perf_counter()-start,'iterations':iters,'parameters':spec,'mae_without_closed_rule':float(mean_absolute_error(y[dev],raw_oof[dev]))}
        records.append(record);oofs[spec['name']]=oof;best_iters[spec['name']]=int(np.median(iters));specs[spec['name']]=spec
        pd.DataFrame(records).to_json(ROOT/'reports/experiments.json',orient='records',force_ascii=False,indent=2)
    # ID provenance is undocumented. Diagnostic ID candidate is never eligible for deployment.
    ranked=sorted([r for r in records if r['kind']!='baseline' and not r['parameters'].get('include_id')],key=lambda r:r['cv_mae'])
    winner=ranked[0]['name'];selected=[winner];weights=[1.0]
    # Fixed 50:50 cross-family blend. No continuous weight search.
    partner=next(r['name'] for r in ranked if r['kind']!=ranked[0]['kind'])
    blend=.5*oofs[winner]+.5*oofs[partner]
    blend_scores=[float(mean_absolute_error(y[va],blend[va])) for _,va in folds]
    blend_mae=float(mean_absolute_error(y[dev],blend[dev]));improvements=[x-z for x,z in zip(ranked[0]['fold_mae'],blend_scores)]
    ensemble={'models':[winner,partner],'weights':[.5,.5],'fold_mae':blend_scores,'cv_mae':blend_mae,'improvement_each_fold':improvements,'accepted':bool(min(improvements)>0 and blend_mae < ranked[0]['cv_mae']*.995)}
    if ensemble['accepted']: selected=[winner,partner];weights=[.5,.5]
    chosen_oof=sum(w*oofs[n] for n,w in zip(selected,weights))
    selected_specs=[specs[n] for n in selected];models=[];columns=[];hold_pred=np.zeros(len(hold));start=time.perf_counter()
    for name,spec,w in zip(selected,selected_specs,weights):
        x=features(a,spec['features']);m,_=fit(spec,x.iloc[dev],y[dev],iterations=best_iters[name]);hold_pred+=w*prediction(m,spec,x.iloc[hold]);columns.append(list(x))
    hold_pred=postprocess(hold_pred,a.iloc[hold]);hold_score=float(mean_absolute_error(y[hold],hold_pred))
    for name,spec in zip(selected,selected_specs):
        x=features(a,spec['features']);m,_=fit(spec,x,y,iterations=best_iters[name]);models.append(m)
    predictor=Predictor(models,selected_specs,weights,columns)
    joblib.dump(predictor,ROOT/'models/pipeline.joblib',compress=3)
    sub=make_submission(predictor,test,sample);sub.to_csv(ROOT/'submissions/submission.csv',index=False)
    reloaded=load_predictor();repeated=make_submission(reloaded,test,sample)
    np.testing.assert_allclose(sub[TARGET],repeated[TARGET],rtol=0,atol=1e-10)
    validation={'seed':seed,'scheme':'62 held-out days, 3 shuffled day-group folds on remaining 248 days; no day overlap','development_days':len(days),'holdout_days':int(a.iloc[hold][DAY].nunique()),'holdout_rows':len(hold),'selected':selected,'weights':weights,'specs':selected_specs,'iterations':{n:best_iters[n] for n in selected},'cv_mae':float(mean_absolute_error(y[dev],chosen_oof[dev])),'fold_mae':[float(mean_absolute_error(y[va],chosen_oof[va])) for _,va in folds],'holdout_mae':hold_score,'holdout_rounded_mae':float(mean_absolute_error(y[hold],np.round(hold_pred))),'ensemble':ensemble,'closed_zero':True,'refit_seconds':time.perf_counter()-start,'reproduction_max_abs_diff':float(abs(sub[TARGET]-repeated[TARGET]).max()),'feature_columns':columns,'training_rows':len(a),'test_rows':len(test)}
    (ROOT/'reports/validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2))
    (ROOT/'models/config.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2))
    versions={k:importlib.metadata.version(k) for k in ['numpy','pandas','scikit-learn','catboost','lightgbm','joblib','streamlit','matplotlib','pytest']}
    (ROOT/'models/versions.json').write_text(json.dumps(versions,indent=2))
    out=a[['id',DAY,HOUR,SEASON,OPEN,RAIN,TARGET]].copy();out['oof_prediction']=chosen_oof;out['holdout_prediction']=np.nan;out.loc[hold,'holdout_prediction']=hold_pred;out['partition']=np.where(np.isin(np.arange(len(a)),dev),'development','holdout')
    for name,p in oofs.items():out['oof_'+name]=p
    out.to_csv(ROOT/'reports/predictions.csv',index=False)
    table=pd.DataFrame(records);table['parameters']=table.parameters.map(json.dumps);table.to_csv(ROOT/'reports/experiments.csv',index=False)
    print(json.dumps(validation,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
