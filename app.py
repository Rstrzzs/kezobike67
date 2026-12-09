"""KezoBike: all predictions use src.pipeline.predict_frame, no training."""
import json
import pandas as pd
import numpy as np
import streamlit as st
from src.pipeline import *

st.set_page_config(page_title='KezoBike · прогноз спроса',page_icon='🚲',layout='wide')
st.markdown('''<style>
.stApp {background:#f5f8f7;color:#152e2b}
div[data-testid="stMetric"] {background:white;border:1px solid #d6e5df;border-radius:14px;padding:20px}
.stButton>button {border-radius:8px} h1,h2,h3 {color:#143e37}
</style>''',unsafe_allow_html=True)

@st.cache_resource
def artifact():return load_predictor()
@st.cache_data
def report():return json.loads((ROOT/'reports/validation.json').read_text())

st.title('🚲 KezoBike')
st.caption('Планирование работы велопроката · прогноз количества аренд за один час')
if not (ROOT/'models/pipeline.joblib').exists():
    st.error('Модель не найдена. Выполните python -m src.train в каталоге проекта.');st.stop()
model=artifact();quality=report()
page=st.radio('Раздел',['Прогноз на час','Сценарии','Пакетный прогноз','Качество модели','Рекомендации оператору'],horizontal=True,label_visibility='collapsed')

def forecast(x):
    return predict_frame(pd.DataFrame([x]),model)[TARGET].iloc[0]

def form_values():
    st.caption('Все поля видимы и изменяемы. Начальные значения — демонстрационный сценарий, а не текущая погода. Номер дня — индекс из соревнования; точная дата неизвестна.')
    with st.form('hour_form'):
        a,b,c=st.columns(3)
        with a:
            day=st.number_input(DAY,1,365,145);hour=st.number_input(HOUR,0,23,15)
            weekday=st.selectbox(WEEKDAY,WEEKDAYS,index=1);season=st.selectbox(SEASON,CATEGORIES[SEASON],index=1)
            holiday=st.selectbox(HOLIDAY,['Нет','Да']);opened=st.selectbox(OPEN,['Да','Нет'])
        with b:
            temp=st.number_input(TEMP,-60.,60.,16.1,step=.1);humidity=st.number_input(HUM,0.,100.,52.,step=1.)
            wind=st.number_input(WIND,0.,60.,1.5,step=.1);visibility=st.number_input(VIS,0.,20000.,20000.,step=100.)
            st.caption('K = °C + 273,15; км/ч = м/с × 3,6. Единицы вычисляются автоматически.')
        with c:
            dew=st.number_input(DEW,-80.,60.,6.2,step=.1);solar=st.number_input(SOLAR,0.,10.,.93,step=.01)
            rain=st.number_input(RAIN,0.,300.,0.,step=.1);snow=st.number_input(SNOW,0.,300.,0.,step=.1)
        submit=st.form_submit_button('Рассчитать спрос',type='primary')
    row={DAY:day,HOUR:hour,WEEKDAY:weekday,SEASON:season,HOLIDAY:holiday,OPEN:opened,TEMP:temp,HUM:humidity,WIND:wind,VIS:visibility,DEW:dew,SOLAR:solar,RAIN:rain,SNOW:snow}
    if submit:
        st.session_state['scenario']=row
        st.session_state['hour_result']=float(forecast(row))
    return row

if page=='Прогноз на час':
    st.header('Погода и календарь → ожидаемый спрос')
    form_values()
    if 'hour_result' in st.session_state:
        st.metric('Ожидается аренд за час',f'{st.session_state.hour_result:,.1f}'.replace(',',' '))
        st.caption('Результат для последнего рассчитанного сценария. После изменения полей нажмите кнопку снова.')
        with st.expander('Параметры рассчитанного сценария'):st.json(st.session_state.scenario)
    st.info('Прогноз числа поездок не определяет необходимое число велосипедов. Для расчёта парка нужны длительность поездок, возвраты и распределение по станциям.')
elif page=='Сценарии':
    st.header('Сравните два варианта')
    st.write('Базовый вариант берётся из последнего расчёта в разделе «Прогноз на час».')
    if 'scenario' not in st.session_state:
        st.info('Сначала заполните все параметры и рассчитайте прогноз на час.')
    else:
        base=st.session_state.scenario.copy()
        with st.expander('Все фиксированные параметры варианта A',expanded=False):st.json(base)
        a,b=st.columns(2)
        with a:
            st.subheader('A · исходный сценарий');pa=forecast(base);st.metric('Аренд за час',f'{pa:.1f}')
        with b:
            st.subheader('B · изменённый сценарий');alt=base.copy()
            alt[HOUR]=st.slider('Час варианта B',0,23,int(base[HOUR]));alt[TEMP]=st.number_input('Температура варианта B, °C',-60.,60.,float(base[TEMP]),step=.1);alt[RAIN]=st.number_input('Осадки варианта B, мм',0.,300.,float(base[RAIN]),step=.1)
            st.caption('Остальные параметры остаются как в A, включая точку росы. Задайте согласованную погоду в основном разделе при необходимости.')
            pb=forecast(alt);st.metric('Аренд за час',f'{pb:.1f}',f'{pb-pa:+.1f}')
        st.warning('Это сравнение прогнозов модели. Оно не доказывает причинный эффект изменения температуры, осадков или часа.')
elif page=='Пакетный прогноз':
    st.header('CSV → прогнозы')
    st.write('UTF-8, запятая, десятичная точка. Нужны все погодные и календарные поля. K и км/ч можно не передавать: они вычисляются из °C и м/с. При отсутствии id будут созданы номера строк с нуля.')
    with st.expander('Схема CSV'):st.code('\n'.join(RAW))
    example=pd.DataFrame([{DAY:145,HOUR:15,TEMP:16.1,HUM:52.,WIND:1.5,VIS:20000.,DEW:6.2,SOLAR:.93,RAIN:0.,SNOW:0.,SEASON:'Весна',HOLIDAY:'Нет',OPEN:'Да',WEEKDAY:'Вторник'}])
    st.download_button('Скачать пример CSV',example.to_csv(index=False).encode('utf-8'),file_name='kezobike_example.csv',mime='text/csv')
    upload=st.file_uploader('Выберите CSV',type=['csv'])
    if upload:
        try:
            x=pd.read_csv(upload,encoding='utf-8');result=predict_frame(x,model)
            st.success(f'Проверено и рассчитано строк: {len(result)}');st.dataframe(result.head(30),hide_index=True)
            st.download_button('Скачать прогнозы',result.to_csv(index=False).encode('utf-8'),file_name='predictions.csv',mime='text/csv')
        except (ValueError,UnicodeDecodeError,pd.errors.ParserError) as e:st.error(f'Не удалось обработать CSV: {e}')
elif page=='Качество модели':
    st.header('Проверено на отдельных днях')
    a,b,c=st.columns(3)
    a.metric('MAE · независимая проверка',f'{quality["holdout_mae"]:.2f}');b.metric('MAE · подбор, OOF',f'{quality["cv_mae"]:.2f}');c.metric('Дней независимой проверки',quality['holdout_days'])
    st.write('Выбор модели: три фолда по дням на 248 днях. Финальная проверка: 62 отложенных дня; их цели не использовались для выбора модели. MAE — среднее абсолютное отклонение числа аренд за час.')
    st.caption('Подбор параметров даёт оптимистичную оценку OOF. Отложенная проверка также не гарантирует качество на будущих периодах. Лидерборд не измерялся.')
    st.write('Выбранное решение: '+', '.join(quality['selected']))
    st.image(str(ROOT/'reports/errors.png'));st.image(str(ROOT/'reports/importance.png'))
    st.caption('Важность признаков показывает чувствительность прогноза при перестановке, а не причинность. Связанные признаки могут делить важность.')
    st.dataframe(pd.read_csv(ROOT/'reports/error_segments.csv'),hide_index=True)
    st.warning('Обучение содержит пропуски и некорректные измерения. Экстремальная погода и другой город могут давать менее надёжные прогнозы. Доверительный интервал не оценён.')
elif page=='Рекомендации оператору':
    st.header('Часы внимания и обслуживания')
    if 'scenario' not in st.session_state:st.info('Сначала рассчитайте сценарий в разделе «Прогноз на час».')
    else:
        base=st.session_state.scenario.copy();day=pd.DataFrame([{**base,HOUR:h} for h in range(24)])
        day['id']=range(24);p=predict_frame(day,model);chart=pd.DataFrame({'Час':range(24),'Ожидаемые аренды':p[TARGET]})
        st.warning('Условный профиль: погода и режим работы одинаковы во все 24 часа, в том числе солнечная радиация. Для оперативного планирования загрузите почасовой прогноз погоды в пакетном разделе.')
        st.line_chart(chart.set_index('Час'))
        peaks=chart.nlargest(3,'Ожидаемые аренды');low=chart.nsmallest(3,'Ожидаемые аренды')
        if chart['Ожидаемые аренды'].max()==chart['Ожидаемые аренды'].min():
            st.info('Прогноз одинаков для всех часов. Выделить пики по этому сценарию нельзя.')
        else:
            st.write('Проверить готовность к повышенному спросу: '+', '.join(f'{int(r["Час"]):02d}:00' for _,r in peaks.iterrows()))
            st.write('Рассмотреть обслуживание при низком спросе: '+', '.join(f'{int(r["Час"]):02d}:00' for _,r in low.iterrows()))
        st.dataframe(chart,hide_index=True)
        st.info('Согласуйте работы с реальными возвратами и загрузкой станций. Число аренд нельзя напрямую переводить в размер парка.')

st.divider();st.caption('KezoBike · учебный проект · только данные организаторов · внешние данные не использовались')
