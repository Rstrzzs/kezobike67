"""Server-rendered visual language with an optional instant theme switch."""
from .pipeline import ROOT
import json
from html import escape,unescape
from urllib.parse import urlparse,urlunparse,parse_qsl,urlencode
import re

def theme_url(url,theme):
    parts=urlparse(unescape(url))
    if parts.scheme or parts.netloc or not parts.path.startswith('/'):
        return url
    query=dict(parse_qsl(parts.query,keep_blank_values=True));query['theme']=theme
    return urlunparse(parts._replace(query=urlencode(query)))

def theme_links(markup,theme):
    # Carry theme through app navigation, form submissions and chart requests.
    # URL state also works when a preview proxy drops application cookies.
    return re.sub(r'\b(href|src|action)="(/[^\"]*)"',lambda m:m[1]+'="'+escape(theme_url(m[2],theme),quote=True)+'"',markup)

ICONS={
'bike':'<circle cx="5.5" cy="16.5" r="4"/><circle cx="18.5" cy="16.5" r="4"/><path d="m5.5 16.5 5-10 8 10h-13l4-8h6M9 4h4m2-1h3l2 5"/>',
'pulse':'<path d="M3 12h4l3-7 4 14 3-7h4"/>',
'sliders':'<path d="M4 7h16M4 17h16"/><circle cx="9" cy="7" r="3"/><circle cx="15" cy="17" r="3"/>',
'upload':'<path d="M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5"/>',
'chart':'<path d="M4 3v17h17M8 15l4-5 4 2 5-7"/>',
'arrow':'<path d="M4 12h16m-6-6 6 6-6 6"/>',
'spark':'<path d="m12 2 2.5 7.5L22 12l-7.5 2.5L12 22l-2.5-7.5L2 12l7.5-2.5Z"/>',
'sun':'<circle cx="12" cy="12" r="4"/><path d="M12 1v2m0 18v2M1 12h2m18 0h2M4 4l1.5 1.5m13 13L20 20M4 20l1.5-1.5m13-13L20 4"/>',
'moon':'<path d="M20.5 14.2A9 9 0 0 1 9.8 3.5a9 9 0 1 0 10.7 10.7Z"/>',
'calendar':'<rect x="3" y="5" width="18" height="16" rx="3"/><path d="M7 2v6m10-6v6M3 11h18m-13 4h2m4 0h2"/>',
'cloud':'<path d="M6 19a5 5 0 1 1 1-10 6 6 0 0 1 11-2 5 5 0 1 1 1 12H6Z"/>',
'check':'<path d="m5 12 4 4L19 6"/>',
'info':'<circle cx="12" cy="12" r="9"/><path d="M12 11v6m0-10v1"/>'}

def icon(name,cls=''):
    return f'<svg class="icon {cls}" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{ICONS[name]}</svg>'

def shell(body,active='/',theme='dark',next_path=None):
    theme=theme if theme in ['dark','light'] else 'dark'
    nav=[('/','pulse','Прогноз на час'),('/scenarios','sliders','Сценарии'),('/batch','upload','Пакетный прогноз'),('/recommendations','calendar','Рекомендации'),('/quality','chart','Качество модели')]
    short={'/':'Прогноз','/scenarios':'Сценарии','/batch':'CSV','/recommendations':'План','/quality':'Качество'}
    links=''.join(f'<a href="{url}" aria-label="{label}" class="nav-link {"active" if url==active else ""}" {"aria-current=page" if url==active else ""}>{icon(symbol)}<span class="nav-full">{label}</span><span class="nav-short">{short[url]}</span>{icon("arrow","nav-arrow")}</a>' for url,symbol,label in nav)
    switch='<form class="theme-switch" action="/theme" method="get" aria-label="Тема оформления"><input type="hidden" name="next" value="'+escape(next_path or active,quote=True)+'">'+''.join(f'<button type="submit" name="value" value="{value}" aria-pressed="{str(theme==value).lower()}" title="{label} тема">{icon(symbol)}<span>{label}</span></button>' for value,symbol,label in [('dark','moon','Тёмная'),('light','sun','Светлая')])+'</form>'
    markup=f'''<!doctype html><html lang="ru" data-theme="{theme}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="theme-color" content="{'#0d1612' if theme=='dark' else '#f4f6f1'}"><title>KezoBike — ритм городского спроса</title><link rel="stylesheet" href="/style.css?v=11"></head><body>'''+f'''
    <aside class="sidebar"><a href="/" class="brand" aria-label="KezoBike"><span class="brand-icon">{icon('bike')}</span><span class="brand-wordmark"><strong>Kezo</strong><span>Bike</span></span><i></i></a><div class="workspace-label">ПЛАНИРОВАНИЕ СПРОСА</div><nav aria-label="Разделы">{links}</nav><div class="sidebar-bottom"><span class="side-orbit">{icon('spark')}</span><strong>Больше ясности.<br>Больше движения.</strong><p>Данные помогают планировать<br>каждый следующий час.</p><span class="project-label">ХАКАТОН 2026</span></div></aside>
    <div class="app"><header class="topbar"><div><span class="top-kicker">KezoBike</span><span class="breadcrumb">/</span><span class="context-label">Аналитика спроса</span></div><div class="topbar-actions"><span class="online"><span></span>Модель готова</span>{switch}</div></header><main>{body}</main><footer><span class="footer-brand">KezoBike<span>®</span></span><p>Прогнозируем аренды за час. Для расчёта парка нужны длительности поездок, возвраты и распределение по станциям.</p><span class="footer-note">На данных организаторов</span></footer></div></body></html>'''
    markup=markup.replace('</head>','<script defer src="/theme.js?v=10"></script><script defer src="/app.js?v=10"></script></head>')
    return theme_links(markup,theme)

def hero():
    art='''<svg viewBox="0 0 470 250" fill="none" aria-hidden="true"><defs><linearGradient id="glow" x1="150" y1="0" x2="350" y2="250"><stop stop-color="#d4f9a5"/><stop offset="1" stop-color="#65b88c"/></linearGradient></defs><circle cx="310" cy="120" r="103" stroke="#ffffff" stroke-opacity=".08"/><circle cx="310" cy="120" r="132" stroke="#ffffff" stroke-opacity=".06"/><path d="M30 212h400M100 229h280M373 50h60M390 65h65M60 100h60" stroke="#8fb3a0" stroke-opacity=".3"/><circle cx="143" cy="167" r="50" stroke="url(#glow)" stroke-width="3"/><circle cx="331" cy="167" r="50" stroke="url(#glow)" stroke-width="3"/><circle cx="143" cy="167" r="39" stroke="#a1c9a0" stroke-opacity=".23"/><circle cx="331" cy="167" r="39" stroke="#a1c9a0" stroke-opacity=".23"/><path d="m143 167 60-110 55 110H143l43-80h109l36 80M202 57h27m-42-13h34m66-18h22l22 60M258 167l-14 17h-15" stroke="#d5f7ad" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/><circle cx="258" cy="167" r="8" fill="#d5f7ad"/><path d="m47 154 20-8m-7 29-20 1m40-61-12-9" stroke="#aac9ac" stroke-width="2" stroke-linecap="round"/><circle cx="365" cy="39" r="18" fill="#d4f9a5" fill-opacity=".14"/><path d="m365 27 3 9 9 3-9 3-3 9-3-9-9-3 9-3Z" fill="#d4f9a5"/></svg>'''
    return f'<section class="hero"><div class="hero-copy"><span class="eyebrow"><i></i> ГОРОДСКАЯ МОБИЛЬНОСТЬ</span><h1>У каждого часа<br>свой <em>ритм.</em></h1><p>Рассчитайте спрос на велопрокат.<br>Подготовьтесь к следующему часу.</p></div><div class="hero-art">{art}<span>ПОГОДА + КАЛЕНДАРЬ + ДАННЫЕ</span></div><span class="hero-index">01 / ПРОГНОЗ</span></section>'

def result_card(prediction=None,values=None):
    if prediction is None:
        inside=f'<div class="empty-orbit">{icon("pulse")}</div><h3>Всё начинается<br>с прогноза</h3><p>Задайте параметры слева.<br>Здесь появится ожидаемое<br>количество аренд за час.</p><div class="waiting"><span></span>Ожидаем ваш сценарий</div>'
    else:
        inside=f'<div class="result-top">{icon("check")} РАСЧЁТ ГОТОВ</div><div class="result-number">{prediction:.1f}</div><p class="result-unit">Ожидается аренд за час</p><div class="result-divider"></div>'
        if values:
            from .pipeline import DAY,HOUR,TEMP,RAIN,OPEN
            inside+=f'<div class="result-context"><span>День {int(float(values[DAY]))}</span><span>{int(float(values[HOUR])):02d}:00</span><span>{float(values[TEMP]):+.1f} °C</span><span>{float(values[RAIN]):g} мм осадков</span></div>'
            if values[OPEN]=='Нет':inside+='<p class="closed-note">Прокат закрыт — прогноз равен нулю.</p>'
            query=urlencode(values)
            inside+=f'<a class="result-compare" href="/scenarios?{escape(query,quote=True)}">Сравнить этот сценарий {icon("arrow")}</a>'
        inside+='<p class="stale-notice" role="status">Параметры изменились. Рассчитайте прогноз заново.</p><span class="result-foot">Один час. Один понятный ориентир.</span>'
    return '<section tabindex="-1" class="forecast-card '+('calculated' if prediction is not None else '')+'"><div class="card-eyebrow">ВАШ ПРОГНОЗ '+icon('spark')+'</div>'+inside+'</section>'

def model_note():
    quality=json.loads((ROOT/'reports/validation.json').read_text())
    return f'<section class="model-note"><div class="model-note-title">{icon("chart")} Проверено на данных</div><div class="model-score">{quality["holdout_mae"]:.2f}<span>MAE</span></div><p>Средняя абсолютная ошибка<br>на {quality["holdout_days"]} отложенных днях.</p><a href="/quality">Как мы проверяли модель {icon("arrow")}</a></section>'
