from src.pipeline import *
from src.hour_bias import load_oof
from src.demand_bias_model import design
from sklearn.linear_model import QuantileRegressor
from scipy import sparse
import itertools,time
a=pd.read_csv(ROOT/'data/train.csv');y=a[TARGET].to_numpy();f=json.loads((ROOT/'reports/folds.json').read_text());previous=pd.read_csv(ROOT/'reports/predictions.csv');cfg={k:json.loads((ROOT/'configs'/f'{k}.json').read_text()) for k in ['refined','calibrated','power','small_trees','histogram']};p=load_oof(a,previous,*cfg.values());dev=np.asarray(f['development_indices'])
base,valid=design(a,p,'three',1);h=pd.to_numeric(a[HOUR]);wd=a[WEEKDAY].map({v:i for i,v in enumerate(WEEKDAYS)});work=(wd<5)&a[HOLIDAY].eq('Нет');typ=np.where(work,0,np.where(wd.eq(5)&a[HOLIDAY].eq('Нет'),1,2));period=np.digitize(h.fillna(0),[7,10,17]);codes=period*3+typ;rows=np.flatnonzero(valid);oh=sparse.csr_matrix((np.ones(len(rows)),(rows,np.asarray(codes)[rows])),shape=(len(a),12));theta=a[DAY].to_numpy()*2*np.pi/365
ctx=load_predictor(ROOT/'models/histogram_pipeline.joblib').context
q=a[[DAY,HOUR]].merge(ctx.reset_index(),on=[DAY,HOUR],how='left')
weather=[q[TEMP+'day_mean'].fillna(0).to_numpy()/20,q[HUM+'day_mean'].fillna(0).to_numpy()/100,np.log1p(q[RAIN+'past6'].fillna(0).to_numpy()),q[SOLAR+'day_mean'].fillna(0).to_numpy()/3,q[WIND+'day_mean'].fillna(0).to_numpy()/5]
season=[np.sin(theta),np.cos(theta),np.sin(2*theta),np.cos(2*theta)]
results=[]
for mode in ['season','weather','both']:
 features=season if mode=='season' else weather if mode=='weather' else season+weather
 x=sparse.hstack([base]+[oh.multiply(v[:,None]) for v in features],format='csr')
 for alpha in [.00075,.001,.0015,.002,.003,.004]:
  q=np.full(len(a),np.nan);start=time.time()
  for fold in f['folds']:
   va=np.asarray(fold['valid']);tr=np.setdiff1d(dev,va);tr=tr[a.iloc[tr][OPEN].eq('Да').to_numpy()&valid[tr]]
   m=QuantileRegressor(quantile=.5,alpha=alpha,fit_intercept=False,solver='highs').fit(x[tr],y[tr]-p[tr]);q[va]=postprocess(p[va]+m.predict(x[va]),a.iloc[va])
  r=dict(mode=mode,alpha=alpha,diagnostic_cv_mae=float(np.mean(abs(q[dev]-y[dev]))),fold_mae=[float(np.mean(abs(q[z['valid']]-y[z['valid']]))) for z in f['folds']]);results.append(r);print(r,flush=True)
results.sort(key=lambda r:r['diagnostic_cv_mae']);(ROOT/'reports/target74/seasonal74_selection.json').write_text(json.dumps(results,indent=2));print('BEST',results[0])
