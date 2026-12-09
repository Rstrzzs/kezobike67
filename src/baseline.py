"""First working baseline, without optional boosting dependencies."""
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error
from .pipeline import ROOT,DAY,HOUR,SEASON,OPEN,TARGET,postprocess,check_submission

class MedianModel:
    def __init__(self, grouped=True): self.grouped=grouped
    def fit(self,x,y):
        a=x.copy();a[TARGET]=np.asarray(y);self.fallback=float(np.median(y))
        self.groups=a.groupby([HOUR,SEASON,OPEN])[TARGET].median().to_dict()
        self.hours=a.groupby(HOUR)[TARGET].median().to_dict()
        return self
    def predict(self,x):
        if not self.grouped:return np.full(len(x),self.fallback)
        return np.array([self.groups.get((r[HOUR],r[SEASON],r[OPEN]),self.hours.get(r[HOUR],self.fallback)) for _,r in x.iterrows()])

def main():
    x=pd.read_csv(ROOT/'data/train.csv');t=pd.read_csv(ROOT/'data/test.csv');s=pd.read_csv(ROOT/'data/sample_submission.csv')
    tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=2026).split(x,groups=x[DAY]))
    metrics={}
    for grouped in [False,True]:
        m=MedianModel(grouped).fit(x.iloc[tr],x[TARGET].iloc[tr])
        metrics['group_median' if grouped else 'median']=mean_absolute_error(x[TARGET].iloc[va],postprocess(m.predict(x.iloc[va]),x.iloc[va]))
    m=MedianModel().fit(x,x[TARGET]);joblib.dump(m,ROOT/'models/baseline.joblib')
    sub=s.copy();sub[TARGET]=s.id.map(pd.Series(postprocess(m.predict(t),t),index=t.id));check_submission(sub,t,s)
    sub.to_csv(ROOT/'submissions/baseline.csv',index=False)
    (ROOT/'reports/baseline.json').write_text(json.dumps(metrics,indent=2))
    print(metrics)
if __name__=='__main__':main()
