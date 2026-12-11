from src.pipeline import *
from src.hour_bias import load_oof
from src.demand_bias import fit_correction
from src.demand_bias_model import design
from src.context import context_features
from lightgbm import LGBMRegressor
import json,time
a=pd.read_csv(ROOT/'data/train.csv');y=a[TARGET].to_numpy();f=json.loads((ROOT/'reports/folds.json').read_text());previous=pd.read_csv(ROOT/'reports/predictions.csv');cfg={k:json.loads((ROOT/'configs'/f'{k}.json').read_text()) for k in ['refined','calibrated','power','small_trees','histogram']};p=load_oof(a,previous,*cfg.values());dev=np.asarray(f['development_indices']);bias=json.loads((ROOT/'configs/demand_bias.json').read_text());qx,valid=design(a,p,bias['grouping'],bias['power']);ctx=load_predictor(ROOT/'models/histogram_pipeline.joblib').context;x=context_features(a,ctx);x['forecast']=np.nan_to_num(p);x=x.replace(-999,np.nan).to_numpy();qbase=np.full(len(a),np.nan)
for fold in f['folds']:
 va=np.asarray(fold['valid']);tr=np.setdiff1d(dev,va);m=fit_correction(qx,y,p,a,tr,valid,bias['alpha']);qbase[va]=postprocess(p[va]+m.predict(qx[va]),a.iloc[va])
results=[]
for leaves in [4,7,15]:
 for n in [100,300,700]:
  start=time.time();q=np.full(len(a),np.nan)
  for fold in f['folds']:
   va=np.asarray(fold['valid']);tr=np.setdiff1d(dev,va);tr=tr[a.iloc[tr][OPEN].eq('Да').to_numpy()&valid[tr]]
   m=LGBMRegressor(n_estimators=n,learning_rate=.03,num_leaves=leaves,min_child_samples=150,objective='regression_l1',reg_lambda=10,colsample_bytree=.8,n_jobs=4,verbosity=-1,random_state=2027)
   m.fit(x[tr],y[tr]-p[tr]);q[va]=postprocess(p[va]+m.predict(x[va]),a.iloc[va])
  for weight in [.25,.5,1.]:
   pred=(1-weight)*qbase+weight*q;r=dict(leaves=leaves,iterations=n,weight=weight,diagnostic_cv_mae=float(np.mean(abs(pred[dev]-y[dev]))),fold_mae=[float(np.mean(abs(pred[z['valid']]-y[z['valid']]))) for z in f['folds']]);results.append(r)
  print(leaves,n,sorted(results[-3:],key=lambda r:r['diagnostic_cv_mae'])[0],time.time()-start,flush=True)
results.sort(key=lambda r:r['diagnostic_cv_mae']);(ROOT/'reports/target74/residual_tree74_selection.json').write_text(json.dumps(results,indent=2));print('BEST',results[0])
