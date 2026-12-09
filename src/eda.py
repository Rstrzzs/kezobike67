import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .pipeline import *

def main():
    a=pd.read_csv(ROOT/'data/train.csv');b=pd.read_csv(ROOT/'data/test.csv');r=ROOT/'reports'
    audit={}
    for name,x in [('train',a),('test',b)]:
        invalid={c:int((x[c].notna() & ~x[c].between(lo,hi)).sum()) for c,(lo,hi) in BOUNDS.items()}
        audit[name]={'shape':list(x.shape),'missing':x.isna().sum().to_dict(),'dtypes':x.dtypes.astype(str).to_dict(),'duplicate_rows':int(x.duplicated().sum()),'duplicate_ids':int(x.id.duplicated().sum()),'duplicate_day_hour':int(x.duplicated([DAY,HOUR]).sum()),'days':sorted(x[DAY].unique().tolist()),'invalid_values':invalid}
        x.describe(include='all').T.to_csv(r/f'{name}_describe.csv')
        pd.DataFrame({'day':x[DAY]}).value_counts().sort_index().to_csv(r/f'{name}_days.csv')
        audit[name]['unit_checks']={}
        for u,v,scale,shift in [(TEMP,KELVIN,1,273.15),(WIND,KMH,3.6,0)]:
            delta=(x[v]-x[u]*scale-shift).abs()
            audit[name]['unit_checks'][u]={'comparable':int(delta.notna().sum()),'mismatches':int((delta>.02).sum()),'max_delta':float(delta.max())}
    audit['day_overlap']=sorted(set(a[DAY])&set(b[DAY]))
    audit['target']=a[TARGET].describe(percentiles=[.5,.9,.95,.99]).to_dict()
    audit['target']['zeros']=int(a[TARGET].eq(0).sum())
    audit['target']['negative']=int(a[TARGET].lt(0).sum())
    audit['duplicate_target_conflicts']=int(a.groupby([DAY,HOUR])[TARGET].nunique().gt(1).sum())
    audit['id_correlations']=a[['id',DAY,HOUR,TARGET]].corr()['id'].to_dict()
    audit['closed_target']=a.groupby(OPEN)[TARGET].agg(['min','max','mean','count']).to_dict('index')
    audit['closed_days']=a[a[OPEN]=='Нет'][DAY].nunique()
    (r/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(2,3,figsize=(15,8))
    ax[0,0].hist(a[TARGET],bins=50,color='#0d9488');ax[0,0].set_title('Распределение числа аренд')
    for axes,c in [(ax[0,1],HOUR),(ax[0,2],WEEKDAY),(ax[1,0],SEASON)]:
        a[a[HOUR]<24].groupby(c)[TARGET].mean().plot.bar(ax=axes,color='#0d9488');axes.set_title('Средний спрос: '+c);axes.tick_params(axis='x',rotation=40)
    ax[1,1].scatter(a[DAY],a[TARGET],s=2,alpha=.25,color='#0d9488');ax[1,1].set_title('Спрос по номеру дня')
    ax[1,2].hist(a[DAY],bins=40,alpha=.6,label='train');ax[1,2].hist(b[DAY],bins=40,alpha=.6,label='test');ax[1,2].legend();ax[1,2].set_title('Распределение дней')
    fig.tight_layout();fig.savefig(r/'eda.png',dpi=150);plt.close(fig)
    for c in [HOUR,WEEKDAY,SEASON,OPEN]:
        a.groupby(c)[TARGET].agg(['count','mean','median']).to_csv(r/f'demand_{RAW.index(c)}.csv')
    clean=features(a,'clean');weather=[TEMP,HUM,WIND,VIS,DEW,SOLAR,RAIN,SNOW]
    clean[weather].replace(-999,np.nan).assign(target=a[TARGET]).corr().to_csv(r/'weather_correlations.csv')
    bins=[]
    for c in weather:
        xx=clean[c].replace(-999,np.nan)
        groups=pd.qcut(xx,q=5,duplicates='drop')
        z=pd.DataFrame({'bin':groups,'target':a[TARGET]}).groupby('bin',observed=True).target.agg(['count','mean','median'])
        z.insert(0,'feature',c);bins.append(z.reset_index().astype({'bin':str}))
    pd.concat(bins).to_csv(r/'weather_demand.csv',index=False)
    print('Audit and EDA saved.')
if __name__=='__main__':main()
