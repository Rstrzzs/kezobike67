from src.pipeline import *
from src.hour_bias import load_oof
from src.demand_bias_model import design
from sklearn.linear_model import QuantileRegressor
from scipy import sparse
import json,time
a=pd.read_csv(ROOT/'data/train.csv');y=a[TARGET].to_numpy();f=json.loads((ROOT/'reports/folds.json').read_text());previous=pd.read_csv(ROOT/'reports/predictions.csv');cfg={k:json.loads((ROOT/'configs'/f'{k}.json').read_text()) for k in ['refined','calibrated','power','small_trees','histogram']};p=load_oof(a,previous,*cfg.values());dev=np.asarray(f['development_indices']);base,valid=design(a,p,'three',1);oh=base[:,:72];level=np.nan_to_num(p)/1000;global_base=sparse.csr_matrix(np.stack([np.ones(len(a)),level],axis=1));hinges=[np.maximum(level-k,0) for k in [.3,.8,1.5,2.5]];global_hinges=sparse.csr_matrix(np.stack(hinges,axis=1));group_hinges=[oh.multiply(v[:,None]) for v in hinges[:3]];results=[]
for mode in ['affine','global_hinges','group_hinges','both_hinges']:
 blocks=[base,global_base]
 if mode in ['global_hinges','both_hinges']:blocks.append(global_hinges)
 if mode in ['group_hinges','both_hinges']:blocks+=group_hinges
 x=sparse.hstack(blocks,format='csr')
 for alpha in [.00025,.0005,.001,.0015,.002,.003,.004,.006]:
  start=time.time();q=np.full(len(a),np.nan)
  for fold in f['folds']:
   va=np.asarray(fold['valid']);tr=np.setdiff1d(dev,va);tr=tr[a.iloc[tr][OPEN].eq('Да').to_numpy()&valid[tr]]
   m=QuantileRegressor(quantile=.5,alpha=alpha,fit_intercept=False,solver='highs').fit(x[tr],y[tr]-p[tr]);q[va]=postprocess(p[va]+m.predict(x[va]),a.iloc[va])
  r=dict(mode=mode,alpha=alpha,diagnostic_cv_mae=float(np.mean(abs(q[dev]-y[dev]))),fold_mae=[float(np.mean(abs(q[z['valid']]-y[z['valid']]))) for z in f['folds']]);results.append(r);print(r,flush=True)
results.sort(key=lambda r:r['diagnostic_cv_mae']);(ROOT/'reports/target74/hierarchical74_selection.json').write_text(json.dumps(results,indent=2));print('BEST',results[0])
