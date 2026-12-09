"""Render explainable operator recommendations without assuming constant weather."""
import html
from .pipeline import DAY,HOUR,OPEN,TARGET,TEMP,RAIN
from .ui import icon

esc=lambda value:html.escape(str(value),quote=True)

def hour_list(items,empty):
    if not items:return '<p class="muted">'+esc(empty)+'</p>'
    return '<ul class="hour-list">'+''.join(f'<li><span>{item["hour"]:02d}:00</span><strong>{item["prediction"]:.1f}<small> аренд/час</small></strong></li>' for item in items)+'</ul>'

def demand_chart(rows,summary):
    # Missing hours remain blank, rather than receiving invented weather or forecasts.
    max_value=max(float(rows[TARGET].max()),1.)
    by_hour={int(row[HOUR]):row for _,row in rows.iterrows()}
    peaks={item['hour'] for item in summary['peaks']}
    low={item['hour'] for item in summary['maintenance']}
    bars=[]
    for hour in range(24):
        x=44+hour*29
        if hour not in by_hour:
            bars.append(f'<path d="M{x} 210h17" stroke="#c6d0bb" stroke-dasharray="3 2"/>')
        else:
            row=by_hour[hour];value=float(row[TARGET]);height=value/max_value*155
            color='#537d38' if hour in peaks else '#afc497' if hour in low else '#d5dfc9'
            note='Закрыто' if row[OPEN]=='Нет' else f'{value:.1f} аренд/час'
            bars.append(f'<rect x="{x}" y="{210-max(height,2):.2f}" width="17" height="{max(height,2):.2f}" rx="4" fill="{color}"><title>{hour:02d}:00 · {esc(note)}</title></rect>')
        if hour%3==0:bars.append(f'<text x="{x+8}" y="237" text-anchor="middle" fill="#8b9b7f" font-size="11">{hour:02d}:00</text>')
    return f'<svg class="demand-chart" viewBox="0 0 760 255" role="img" aria-label="Прогноз аренд по часам дня {summary["day"]}"><text x="42" y="24" fill="#8b9b7f" font-size="11">{max_value:.1f} аренд/час · максимум профиля</text><path d="M40 211h700" stroke="#e1e8d8"/>'+''.join(bars)+'</svg>'

def recommendations_page(message='',rows=None,summaries=None,demo=False):
    body='<div class="page-intro"><span class="eyebrow">РЕШЕНИЯ ДЛЯ ОПЕРАТОРА</span><h1>Спрос по часам.<br>Действия по делу.</h1><p>Загрузите календарь, погоду и режим работы для каждого прогнозируемого часа. Выделим пики спроса и возможные периоды обслуживания.</p></div>'+message
    body+='<form class="standard-form" method="post" action="/recommendations" enctype="multipart/form-data"><div class="upload-title"><span>'+icon('calendar')+'</span>Почасовой план</div><p class="muted">CSV в той же схеме, что и пакетный прогноз. Одна строка на час. Погода для каждого часа считается известной заранее; недостающие часы не заполняются.</p><label>CSV с погодой и календарём<input required type="file" name="csv" accept=".csv,text/csv"></label><div class="upload-actions"><button name="action" value="preview">Получить рекомендации '+icon('arrow')+'</button><button name="action" value="download">Скачать почасовой прогноз</button></div><p class="muted">Для начала можно <a class="text-link" href="/recommendations?demo=1">посмотреть пример</a> или <a class="text-link" href="/example.csv">скачать пример CSV</a>.</p></form>'
    if summaries:
        if demo:body+='<div class="demo-note">'+icon('info')+'Демонстрация на 24 часах одного дня из test организаторов. Это не текущая погода и не измеренный бизнес-эффект.</div>'
        body+='<div class="panel"><h3>Как читать рекомендации</h3><p>Сравниваем только загруженные открытые часы одного дня. До трёх часов выше медианы отмечаем как пики; до трёх ниже медианы — как возможное время обслуживания. Закрытые часы в этот рейтинг не включаем. При одинаковом спросе искусственные пики не создаём.</p><p>Это правило планирования по прогнозам модели. Сверьте его с возвратами, загрузкой станций и рабочими сменами.</p></div>'
        if len(summaries)>1:
            all_days=[]
            for summary in summaries:
                high=', '.join(f'{v["hour"]:02d}:00 ({v["prediction"]:.1f})' for v in summary['peaks']) or 'Нет выраженных пиков'
                low=', '.join(f'{v["hour"]:02d}:00 ({v["prediction"]:.1f})' for v in summary['maintenance']) or 'Нет выраженных минимумов'
                all_days.append(f'<tr><td>{summary["day"]}</td><td>{summary["hours"]}/24</td><td>{high}</td><td>{low}</td></tr>')
            body+='<section class="panel"><h3>Рекомендации по всем загруженным дням</h3><div class="scroll"><table><thead><tr><th>День</th><th>Часов</th><th>Повышенный спрос (аренд/час)</th><th>Возможное обслуживание (аренд/час)</th></tr></thead><tbody>'+''.join(all_days)+'</tbody></table></div><p class="muted">Подробный профиль ниже — для первого дня файла по номеру дня.</p></section>'
        summary=summaries[0];day_rows=rows[rows[DAY]==summary['day']]
        body+=f'<section class="panel"><div class="profile-heading"><h3>День наблюдения {summary["day"]}</h3><span class="step-pill">Загружено {summary["hours"]} из 24 часов</span></div>'
        if summary['hours']<24:body+='<p class="coverage-note">День неполный: рекомендации относятся только к загруженным часам. На графике пропуски показаны пунктиром.</p>'
        body+=demand_chart(day_rows,summary)+'<div class="chart-legend"><span><i></i>Прогноз</span><span><i class="high"></i>Повышенный спрос</span><span><i class="low"></i>Возможное обслуживание</span></div></section>'
        high_empty='Прокат закрыт во все загруженные часы.' if not summary['open_hours'] else 'Выраженных пиков среди открытых часов нет.'
        low_empty='Время работ в закрытом прокате согласуйте с оператором.' if not summary['open_hours'] else 'Выраженных минимумов среди открытых часов нет.'
        body+='<div class="operator-grid"><section class="operator-card peak"><span class="eyebrow">ПОДГОТОВИТЬСЯ К СПРОСУ</span><h3>Часы повышенного внимания</h3>'+hour_list(summary['peaks'],high_empty)+'<p>Проверьте доступность велосипедов и готовность персонала. Планируйте перераспределение только с учётом данных по станциям.</p></section><section class="operator-card"><span class="eyebrow">РАССМОТРЕТЬ ОБСЛУЖИВАНИЕ</span><h3>Часы меньшего спроса</h3>'+hour_list(summary['maintenance'],low_empty)+'<p>Согласуйте обслуживание с возвратами и загрузкой станций. Низкий прогноз не гарантирует отсутствия клиентов.</p></section></div>'
        if summary['median'] is not None:body+=f'<p class="muted">Медиана прогноза по открытым часам дня: {summary["median"]:.1f} аренд/час. Закрытых часов в файле для этого дня: {summary["closed_hours"]}.</p>'
        detail=day_rows[[HOUR,TEMP,RAIN,OPEN,TARGET]].copy();detail[TARGET]=detail[TARGET].round(1)
        body+='<details class="panel"><summary>Все часы выбранного дня и параметры прогноза</summary><div class="scroll">'+detail.to_html(index=False,escape=True)+'</div></details>'
    body+='<div class="demo-note">'+icon('info')+'Число аренд нельзя напрямую переводить в необходимое число велосипедов. Для расчёта парка нужны длительности поездок, возвраты и распределение по станциям. Экономия и эффект рекомендаций не измерены.</div>'
    return body
