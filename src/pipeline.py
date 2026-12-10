"""Shared, target-free feature transformations and saved inference pipeline."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TARGET = 'Количество аренд'
DAY, HOUR = 'День наблюдения', 'Час'
TEMP, KELVIN = 'Температура воздуха, °C', 'Температура воздуха, К'
WIND, KMH = 'Скорость ветра, м/с', 'Скорость ветра, км/ч'
HUM, VIS = 'Влажность, %', 'Видимость, м'
DEW, SOLAR = 'Температура точки росы, °C', 'Солнечная радиация, МДж/м²'
RAIN, SNOW = 'Количество осадков, мм', 'Высота снежного покрова, см'
SEASON, HOLIDAY, OPEN, WEEKDAY = 'Сезон', 'Праздничный день', 'Работа велопроката', 'День недели'
WEEKDAYS = ['Понедельник','Вторник','Среда','Четверг','Пятница','Суббота','Воскресенье']
CATEGORIES = {SEASON:['Зима','Весна','Лето','Осень'], HOLIDAY:['Нет','Да'], OPEN:['Нет','Да'], WEEKDAY:WEEKDAYS}
RAW = ['id',DAY,HOUR,TEMP,HUM,WIND,VIS,DEW,SOLAR,RAIN,SNOW,SEASON,HOLIDAY,OPEN,KELVIN,KMH,WEEKDAY]
# Physical / instrument plausibility limits, not learned from validation or target.
BOUNDS = {DAY:(1,365),HOUR:(0,23),TEMP:(-60,60),KELVIN:(213.15,333.15),HUM:(0,100),WIND:(0,60),KMH:(0,216),VIS:(0,20000),DEW:(-80,60),SOLAR:(0,10),RAIN:(0,300),SNOW:(0,300)}

def features(frame, mode='enhanced', include_id=False):
    if mode == 'demand_v2':
        x = features(frame, 'enhanced', include_id).replace(-999, np.nan)
        x = x.drop(columns=[c for c in x if c.startswith('invalid_')])
        wd, h, t = x[WEEKDAY], x[HOUR], x[TEMP]
        x['workday'] = ((wd < 5) & (x[HOLIDAY] == 0)).astype(float)
        x['hour_workday'] = h + 24*x['workday']
        x['weekend_hour'] = h*(1-x['workday'])
        x['temp_hour'] = t*h
        x['temp_season'] = t*x[SEASON]
        x['humidity_dew'] = t-(100-x[HUM])/5
        x['relative_humidity_physical'] = 100*np.exp(17.625*x[DEW]/(243.04+x[DEW])-17.625*t/(243.04+t))
        x['month_index'] = (x[DAY]-1)/30.4375
        x['radiation_hour'] = x[SOLAR]/np.maximum(np.sin(np.pi*(h-6)/12), .05)
        for c in [RAIN, SNOW, WIND, SOLAR]:
            x['log_'+c] = np.log1p(x[c])
        return x.fillna(-999).astype(float)
    x = frame[RAW].copy()
    for c in set(RAW)-set(CATEGORIES):
        x[c] = pd.to_numeric(x[c], errors='coerce').replace([np.inf,-np.inf],np.nan)
    flags = {}
    if mode != 'raw':
        for c,(lo,hi) in BOUNDS.items():
            flags['invalid_'+c] = x[c].isna() | ~x[c].between(lo,hi)
            x[c] = x[c].where(x[c].between(lo,hi))
        # Alternate units repair only missing/impossible measurements; no target is used.
        x[TEMP] = x[TEMP].fillna(x[KELVIN]-273.15)
        x[WIND] = x[WIND].fillna(x[KMH]/3.6)
        x = x.drop(columns=[KELVIN,KMH])
    for c,values in CATEGORIES.items():
        x[c] = x[c].map({v:i for i,v in enumerate(values)}).fillna(-1)
    if mode == 'enhanced':
        wd = x[WEEKDAY]
        for name,value,period in [('hour',x[HOUR],24),('weekday',wd,7),('day_index',x[DAY],365)]:
            x[name+'_sin'] = np.sin(2*np.pi*value/period)
            x[name+'_cos'] = np.cos(2*np.pi*value/period)
        x['hour_weekday'] = x[HOUR]*7+wd
        x['hour_season'] = x[HOUR]*4+x[SEASON]
        x['hour_open'] = x[HOUR]*(x[OPEN]==1)
        x['temp_humidity'] = x[TEMP]*x[HUM]/100
        x['dew_gap'] = x[TEMP]-x[DEW]
        x['rain_present'] = (x[RAIN]>0).astype(float).where(x[RAIN].notna())
        x['snow_present'] = (x[SNOW]>0).astype(float).where(x[SNOW].notna())
        x['day_index_squared'] = (x[DAY]/365)**2
        for name,value in flags.items():
            x[name] = value.astype(int)
    if not include_id:
        x = x.drop(columns='id')
    return x.astype(float).fillna(-999.0)

def validate_input(frame):
    """Strict external-input validation; training tolerates audited corruptions."""
    x = frame.copy()
    if 'id' not in x:
        x['id'] = np.arange(len(x))
    if TEMP in x and KELVIN not in x:
        x[KELVIN] = pd.to_numeric(x[TEMP],errors='coerce')+273.15
    if WIND in x and KMH not in x:
        x[KMH] = pd.to_numeric(x[WIND],errors='coerce')*3.6
    missing = sorted(set(RAW)-set(x))
    if missing:
        raise ValueError('Не хватает столбцов: '+', '.join(missing))
    if len(x)==0:
        raise ValueError('CSV не содержит строк.')
    if len(x)>100000:
        raise ValueError('Допустимо не более 100 000 строк.')
    if x['id'].isna().any() or x['id'].duplicated().any():
        raise ValueError('Идентификаторы должны быть заполненными и уникальными.')
    for c,values in CATEGORIES.items():
        if not x[c].isin(values).all():
            raise ValueError(f'{c}: допустимы '+', '.join(values))
    for c,(lo,hi) in BOUNDS.items():
        v = pd.to_numeric(x[c],errors='coerce')
        bad = ~np.isfinite(v) | ~v.between(lo,hi)
        if c in [DAY,HOUR]:
            bad |= v.mod(1).ne(0)
        if bad.any():
            rows = ', '.join(map(str,np.flatnonzero(bad)[:5]+1))
            raise ValueError(f'{c}: ожидается число от {lo} до {hi}; строки {rows}.')
        x[c] = v
    if not np.allclose(x[KELVIN],x[TEMP]+273.15,atol=.02):
        raise ValueError('Температуры в °C и K не согласованы.')
    if not np.allclose(x[KMH],x[WIND]*3.6,atol=.02):
        raise ValueError('Скорости ветра в м/с и км/ч не согласованы.')
    return x[RAW]

def postprocess(pred, frame, closed_zero=True):
    p = np.maximum(np.asarray(pred,dtype=float),0)
    if closed_zero:
        p[np.asarray(frame[OPEN]=='Нет')] = 0
    return p

class Predictor:
    def __init__(self, models, specs, weights, feature_columns, closed_zero=True):
        self.models,self.specs,self.weights = models,specs,weights
        self.feature_columns,self.closed_zero = feature_columns,closed_zero

    def predict(self, frame):
        out = np.zeros(len(frame))
        for model,spec,w,columns in zip(self.models,self.specs,self.weights,self.feature_columns):
            x = features(frame,spec['features'],spec.get('include_id',False))[columns]
            p = model.predict(x.to_numpy() if spec['kind']=='lgb' else x)
            if spec.get('log_target'):
                p = np.expm1(p)
            out += w*p
        return postprocess(out,frame,self.closed_zero)

def load_predictor(path=None):
    return joblib.load(path or ROOT/'models/pipeline.joblib')

def predict_frame(frame, predictor=None):
    x = validate_input(frame)
    pred = (predictor or load_predictor()).predict(x)
    return pd.DataFrame({'id':x['id'].to_numpy(), TARGET:pred})

def check_submission(sub, test, sample):
    assert list(sub)==list(sample), 'Неверные столбцы'
    assert len(sub)==len(test)==len(sample), 'Неверное количество строк'
    assert sub['id'].is_unique and test['id'].is_unique and sample['id'].is_unique
    assert np.array_equal(sub.id,sample.id), 'Порядок id отличается от шаблона'
    assert set(sub.id)==set(test.id), 'Набор id отличается от test'
    assert np.isfinite(sub[TARGET]).all() and (sub[TARGET]>=0).all()

def make_submission(predictor, test, sample):
    values = pd.Series(predictor.predict(test),index=test.id)
    result = sample.copy()
    result[TARGET] = result.id.map(values)
    check_submission(result,test,sample)
    return result
