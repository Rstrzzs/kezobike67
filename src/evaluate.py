"""Read saved holdout predictions and compute error diagnostics without fitting."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .pipeline import *
from .train import fit,prediction

def main():
    r=ROOT/'reports';out=pd.read_csv(r/'predictions.csv');v=json.loads((r/'validation.json').read_text())
    h=out[out.partition=='holdout'].copy();h['prediction']=h.holdout_prediction;h['absolute_error']=abs(h[TARGET]-h.prediction)
    h['Дождь']=np.where(h[RAIN].isna() | ~h[RAIN].between(0,300),'Неизвестно',np.where(h[RAIN]>0,'Есть','Нет'))
    summaries=[]
    for column in [HOUR,SEASON,OPEN,'Дождь']:
        z=h.groupby(column).absolute_error.agg(['mean','count']).reset_index();z.columns=['group','mae','rows'];z.insert(0,'feature',column);summaries.append(z)
    pd.concat(summaries).to_csv(r/'error_segments.csv',index=False)
    h.sort_values('absolute_error',ascending=False).head(30).to_csv(r/'largest_errors.csv',index=False)
    # OOF diagnostic has some corrupt train rows. Also report valid-input holdout subset.
    train=pd.read_csv(ROOT/'data/train.csv');valid=np.ones(len(train),dtype=bool)
    for c,(lo,hi) in BOUNDS.items():valid &= train[c].between(lo,hi).to_numpy()
    for c in CATEGORIES:valid &= train[c].isin(CATEGORIES[c]).to_numpy()
    mask=valid[h.index]
    v['holdout_complete_plausible_rows']=int(mask.sum())
    v['holdout_complete_plausible_mae']=float(h.loc[mask,'absolute_error'].mean())
    v['fold_mean_mae']=float(np.mean(v['fold_mae']));v['fold_std_mae']=float(np.std(v['fold_mae']))
    (r/'validation.json').write_text(json.dumps(v,ensure_ascii=False,indent=2))
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(1,3,figsize=(15,4))
    ax[0].scatter(h[TARGET],h.prediction,s=7,alpha=.4,color='#0d9488');ax[0].plot([0,3500],[0,3500],color='#64748b');ax[0].set(xlabel='Факт',ylabel='Прогноз',title='Независимые дни')
    h[h[HOUR]<24].groupby(HOUR).absolute_error.mean().plot.bar(ax=ax[1],color='#0d9488');ax[1].set_title('MAE по часам')
    h.groupby(SEASON).absolute_error.mean().plot.bar(ax=ax[2],color='#0d9488');ax[2].set_title('MAE по сезонам');ax[2].tick_params(axis='x',rotation=25)
    fig.tight_layout();fig.savefig(r/'errors.png',dpi=150);plt.close(fig)
    # Permutation importance on held-out raw fields using development-trained models.
    # Permute both unit representations together to preserve the units invariant.
    fold=json.loads((r/'folds.json').read_text());dev=fold['development_indices'];hold=fold['holdout_indices'];models=[];columns=[]
    for name,spec in zip(v['selected'],v['specs']):
        x=features(train,spec['features']);m,_=fit(spec,x.iloc[dev],train[TARGET].iloc[dev],iterations=v['iterations'][name]);models.append(m);columns.append(list(x))
    model=Predictor(models,v['specs'],v['weights'],columns)
    base=train.iloc[hold].copy();baseline=np.mean(abs(base[TARGET]-model.predict(base)));rng=np.random.default_rng(2026)
    groups=[[DAY],[HOUR],[TEMP,KELVIN],[WIND,KMH]]+[[c] for c in [HUM,VIS,DEW,SOLAR,RAIN,SNOW,SEASON,HOLIDAY,OPEN,WEEKDAY]]
    importance=[]
    for group in groups:
        scores=[]
        for repeat in range(3):
            shuffled=base.copy();order=rng.permutation(len(base));shuffled[group]=base[group].iloc[order].to_numpy();scores.append(float(np.mean(abs(base[TARGET]-model.predict(shuffled)))-baseline))
        importance.append({'feature':' + '.join(group),'mae_increase':float(np.mean(scores)),'std':float(np.std(scores))})
    imp=pd.DataFrame(importance).sort_values('mae_increase',ascending=False);imp.to_csv(r/'permutation_importance.csv',index=False)
    fig,ax=plt.subplots(figsize=(10,6));imp.head(12).iloc[::-1].plot.barh(x='feature',y='mae_increase',legend=False,ax=ax,color='#0d9488');ax.set_title('Permutation importance: прирост MAE, 3 повтора');ax.set_xlabel('Прирост MAE');ax.set_ylabel('');fig.tight_layout();fig.savefig(r/'importance.png',dpi=150);plt.close(fig)
    print(f'Holdout MAE: {v["holdout_mae"]:.4f}; CV: {v["cv_mae"]:.4f}')
if __name__=='__main__':main()
