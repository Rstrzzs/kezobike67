"""Operational heuristics based only on forecasts for explicitly supplied hours."""
import pandas as pd
from .pipeline import DAY,HOUR,OPEN,TARGET,validate_input,predict_frame

def recommend(frame,predictor=None):
    x=validate_input(frame).reset_index(drop=True)
    if x.duplicated([DAY,HOUR]).any():
        raise ValueError('Для рекомендаций нужна одна строка на каждый час дня. Найдены повторы пары «день–час». Разные сценарии загружайте отдельно.')
    predicted=predict_frame(x,predictor)
    x[TARGET]=predicted[TARGET].to_numpy()
    x=x.sort_values([DAY,HOUR]).reset_index(drop=True)
    summaries=[]
    for day,rows in x.groupby(DAY,sort=True):
        operating=rows[rows[OPEN]=='Да']
        median=float(operating[TARGET].median()) if len(operating) else None
        if len(operating):
            high=operating[operating[TARGET]>median].nlargest(3,TARGET)
            low=operating[operating[TARGET]<median].nsmallest(3,TARGET)
        else:high=low=operating
        def hours(values):
            return [{'hour':int(row[HOUR]),'prediction':float(row[TARGET])} for _,row in values.iterrows()]
        summaries.append({'day':int(day),'hours':len(rows),'open_hours':len(operating),'closed_hours':int((rows[OPEN]=='Нет').sum()),'median':median,'peaks':hours(high),'maintenance':hours(low)})
    return x,summaries
