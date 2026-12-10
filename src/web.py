"""Server-rendered fallback UI: no JavaScript and no WebSocket dependency."""
import argparse
import html
import io
import json
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, HTTPServer,ThreadingHTTPServer
from http.cookies import SimpleCookie,CookieError
from urllib.parse import parse_qs, urlparse
import pandas as pd
from .pipeline import *

DEFAULT={DAY:145,HOUR:15,TEMP:16.1,HUM:52,WIND:1.5,VIS:20000,DEW:6.2,SOLAR:.93,RAIN:0,SNOW:0,SEASON:'Весна',HOLIDAY:'Нет',OPEN:'Да',WEEKDAY:'Вторник'}
esc=lambda x:html.escape(str(x),quote=True)
MODEL=None

from .ui import shell,hero,icon,result_card,model_note,theme_url
from .operator import recommend
from .operator_ui import recommendations_page

def fields(values=DEFAULT):
    groups=[('calendar','Календарь и режим работы',[DAY,HOUR,WEEKDAY,SEASON,HOLIDAY,OPEN]),('sun','Погода и окружающая среда',[TEMP,HUM,WIND,DEW,VIS,SOLAR]),('cloud','Осадки и снежный покров',[RAIN,SNOW])]
    labels={TEMP:'Температура воздуха · °C',HUM:'Влажность · %',WIND:'Ветер · м/с',VIS:'Видимость · м',DEW:'Точка росы · °C',SOLAR:'Солнечная радиация · МДж/м²',RAIN:'Осадки · мм',SNOW:'Снежный покров · см'}
    sections=[]
    for i,(symbol,title,columns) in enumerate(groups,1):
        controls=[]
        for c in columns:
            value=values.get(c,DEFAULT[c])
            if c in CATEGORIES:
                control='<select aria-label="'+esc(labels.get(c,c))+'" name="'+esc(c)+'">'+''.join('<option'+(' selected' if str(v)==str(value) else '')+'>'+esc(v)+'</option>' for v in CATEGORIES[c])+'</select>'
            else:
                lo,hi=BOUNDS[c];step='1' if c in [DAY,HOUR] else 'any'
                control=f'<input required type="number" aria-label="{esc(labels.get(c,c))}" name="{esc(c)}" value="{esc(value)}" min="{lo}" max="{hi}" step="{step}">'
            controls.append('<label>'+esc(labels.get(c,c))+control+'</label>')
        help_note='<p class="field-help">'+icon('info')+'Номер дня — индекс из соревнования. Точная дата неизвестна.</p>' if i==1 else '<p class="field-help">'+icon('info')+'Температура в K и скорость в км/ч рассчитываются автоматически.</p>' if i==2 else ''
        sections.append(f'<section class="form-section"><h3 class="form-section-title">{icon(symbol)}{title}<span class="section-num">0{i}</span></h3><div class="grid">'+''.join(controls)+'</div>'+help_note+'</section>')
    return ''.join(sections)

def hour_page(message='',values=DEFAULT,prediction=None):
    examples=json.loads((ROOT/'configs/example_scenarios.json').read_text())
    presets='<form class="example-form" action="/example" method="post"><span>Попробуйте пример</span>'+''.join('<button name="key" value="'+esc(example['key'])+'" data-example="'+esc(json.dumps(example['values'],ensure_ascii=False))+'">'+esc(example['label'])+'</button>' for example in examples)+'</form><p class="example-source" role="status">Примеры из данных организаторов. Это не текущая погода.</p>'
    return hero()+'''<div class="section-heading"><div><h2>Прогноз на час</h2><p>Ваш сценарий. Погода и календарь.</p></div><span class="step-pill">14 параметров</span></div>'''+message+presets+'<div class="forecast-layout"><form class="forecast-form" method="post" action="/predict">'+fields(values)+'<div class="form-actions"><span>Начальные значения — пример сценария,<br>а не текущая погода.</span><button>Рассчитать спрос '+icon('arrow')+'</button></div></form><aside class="forecast-aside">'+result_card(prediction,values)+model_note()+'</aside></div><div class="explain-note">'+icon('info')+'Количество аренд — ориентир для планирования спроса. Оно не определяет необходимое число велосипедов.</div>'

def scenario_page(message='',values=DEFAULT,alternative=None):
    alt=alternative or {HOUR:18,TEMP:20,RAIN:0}
    return '<div class="page-intro"><span class="eyebrow">ДВА ВАРИАНТА — ОДНА МОДЕЛЬ</span><h1>А если погода изменится?</h1><p>Сравните спрос в двух сценариях. Для варианта B изменятся час, температура и осадки; остальные параметры останутся как в A.</p></div>'+message+'<form class="standard-form scenario-form" method="post" action="/scenarios">'+fields(values)+f'''<div class="scenario-bottom"><h3>Изменения для варианта B</h3><div class="grid"><label>Час B<input required type="number" name="alt_hour" min="0" max="23" step="1" value="{esc(alt[HOUR])}"></label><label>Температура B · °C<input required type="number" name="alt_temp" min="-60" max="60" step="any" value="{esc(alt[TEMP])}"></label><label>Осадки B · мм<input required type="number" name="alt_rain" min="0" max="300" step="any" value="{esc(alt[RAIN])}"></label></div><button>Сравнить сценарии</button></div></form><p class="muted">Сравнение прогнозов не доказывает причинный эффект. При изменении температуры точка росы остаётся как в A: задавайте согласованные значения погоды.</p>'''

def batch_page(message=''):
    return '<div class="page-intro"><span class="eyebrow">ОТ ФАЙЛА К РЕШЕНИЮ</span><h1>Больше часов. Один файл.</h1><p>Загрузите погодные и календарные параметры. Мы проверим данные и рассчитаем спрос для каждой строки.</p></div>'+message+'<form class="standard-form" method="post" action="/batch" enctype="multipart/form-data"><div class="upload-title"><span>'+icon('upload')+'</span>Ваш файл с параметрами</div><div class="upload-meta"><span>Формат CSV</span><span>До 20 МБ</span><span>Кодировка UTF-8</span></div><label>Выберите CSV-файл<input required type="file" name="csv" accept=".csv,text/csv"></label><div class="upload-actions"><button name="action" value="preview">Проверить и показать '+icon('arrow')+'</button><button name="action" value="download">'+icon('upload')+'Скачать прогнозы</button></div></form><div class="panel"><h3>Пара минут на подготовку</h3><p>Используйте запятую как разделитель и точку для десятичных чисел. Все погодные и календарные поля обязательны. K и км/ч вычисляются из °C и м/с; при отсутствии id создаются номера строк с нуля.</p><details><summary>Показать обязательные столбцы</summary><pre>'+esc('\n'.join(c for c in RAW if c not in ['id',KELVIN,KMH]))+'</pre></details></div>'

class Handler(BaseHTTPRequestHandler):
    def theme(self):
        explicit=parse_qs(urlparse(self.path).query).get('theme',[''])[0]
        if explicit in ['dark','light']:return explicit
        try:
            cookie=SimpleCookie(self.headers.get('Cookie',''))
            value=cookie['bikepulse_theme'].value if 'bikepulse_theme' in cookie else 'dark'
        except CookieError:value='dark'
        return value if value in ['dark','light'] else 'dark'

    def render(self,body,active='/'):
        next_path=self.path if self.command=='GET' else active
        return shell(body,active,theme=self.theme(),next_path=next_path)

    def send(self,data,status=200,content_type='text/html; charset=utf-8',download=False):
        body=data.encode('utf-8') if isinstance(data,str) else data
        static=urlparse(self.path).path in ['/style.css','/theme.js','/app.js'] and bool(parse_qs(urlparse(self.path).query).get('v'))
        self.send_response(status);self.send_header('Content-Type',content_type);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','private, max-age=86400' if static else 'no-store')
        if download:self.send_header('Content-Disposition','attachment; filename="'+(download if isinstance(download,str) else 'predictions.csv')+'"')
        self.end_headers();self.wfile.write(body)

    def do_GET(self):
        path=urlparse(self.path).path
        if path=='/theme':
            query=parse_qs(urlparse(self.path).query);value=query.get('value',['dark'])[0]
            value=value if value in ['dark','light'] else 'dark'
            target=query.get('next',['/'])[0];parsed=urlparse(target)
            if parsed.scheme or parsed.netloc or parsed.path not in ['/','/scenarios','/batch','/recommendations','/quality']:
                target='/'
            else:target=parsed.path+('?demo=1' if parse_qs(parsed.query).get('demo')==['1'] else '')
            target=theme_url(target,value)
            self.send_response(303);self.send_header('Location',target)
            self.send_header('Set-Cookie',f'bikepulse_theme={value}; Path=/; Max-Age=31536000; SameSite=Lax; HttpOnly')
            self.send_header('Cache-Control','no-store');self.send_header('Content-Length','0');self.end_headers();return
        if path=='/health':return self.send('ok',content_type='text/plain')
        if path=='/style.css':return self.send((ROOT/'src/static/style.css').read_bytes(),content_type='text/css; charset=utf-8')
        if path=='/theme.js':return self.send((ROOT/'src/static/theme.js').read_bytes(),content_type='application/javascript; charset=utf-8')
        if path=='/app.js':return self.send((ROOT/'src/static/app.js').read_bytes(),content_type='application/javascript; charset=utf-8')
        if path=='/':return self.send(self.render(hour_page()))
        if path=='/example':
            key=parse_qs(urlparse(self.path).query).get('key',[''])[0]
            example=next((x for x in json.loads((ROOT/'configs/example_scenarios.json').read_text()) if x['key']==key),None)
            if not example:return self.send(self.render(hour_page('<p class="error">Выберите один из доступных примеров.</p>')),400)
            return self.send(self.render(hour_page(values=example['values'])))
        if path=='/scenarios':
            params={k:v[0] for k,v in parse_qs(urlparse(self.path).query).items()}
            if any(c in params for c in DEFAULT):
                row={c:params.get(c,'') for c in DEFAULT}
                try:validate_input(pd.DataFrame([row]))
                except ValueError as error:return self.send(self.render(scenario_page('<p class="error">'+esc(error)+'</p>'),'/scenarios'),400)
                return self.send(self.render(scenario_page(values=row),'/scenarios'))
            return self.send(self.render(scenario_page(),'/scenarios'))
        if path=='/batch':return self.send(self.render(batch_page(),'/batch'))
        if path=='/example.csv':
            example=pd.DataFrame(json.loads((ROOT/'configs/example_day.json').read_text()))
            return self.send(example.to_csv(index=False),content_type='text/csv; charset=utf-8',download='kezobike_example.csv')
        if path=='/submission.csv':
            return self.send((ROOT/'submissions/submission.csv').read_bytes(),content_type='text/csv; charset=utf-8',download='submission.csv')
        if path=='/recommendations':
            if parse_qs(urlparse(self.path).query).get('demo')==['1']:
                example=pd.DataFrame(json.loads((ROOT/'configs/example_day.json').read_text()))
                rows,summaries=recommend(example,MODEL)
                return self.send(self.render(recommendations_page(rows=rows,summaries=summaries,demo=True),'/recommendations'))
            return self.send(self.render(recommendations_page(),'/recommendations'))
        if path=='/quality':
            v=json.loads((ROOT/'reports/validation.json').read_text())
            body=f'<div class="page-intro"><span class="eyebrow">ПРОВЕРКА НА ОТДЕЛЬНЫХ ДНЯХ</span><h1>Цифры, которым есть объяснение.</h1><p>Среднее абсолютное отклонение числа аренд за час. Ни один день итоговой проверки не участвовал в выборе модели.</p></div><div class="quality-grid"><section class="quality-tile"><span>НЕЗАВИСИМАЯ ПРОВЕРКА</span><strong>{v["holdout_mae"]:.2f}</strong><p>MAE на отложенных днях</p></section><section class="quality-tile"><span>ПОДБОР МОДЕЛИ</span><strong>{v["cv_mae"]:.2f}</strong><p>OOF MAE на трёх фолдах</p></section><section class="quality-tile"><span>ОТЛОЖЕННЫЕ ДНИ</span><strong>{v["holdout_days"]}</strong><p>Для независимой проверки</p></section></div><section class="panel"><h3>Как устроена проверка</h3><p>На 248 днях — три фолда по дням, seed 2026. Модели: {esc(", ".join(v["selected"]))}; веса: {esc(str(v["weights"]))}. Подбор выполнен на development OOF. Отложенная выборка та же, что в предыдущей версии: это повторная проверка, а не новый слепой тест. OOF после подбора может быть оптимистичной оценкой.</p></section><div class="panel"><h3>Где модель ошибается</h3><img src="/errors.png" alt="Ошибки модели"></div><p class="muted">Качество на будущем периоде или в другом городе не гарантируется. Интервалы и бизнес-эффект не измерены.</p>'
            segments=pd.read_csv(ROOT/'reports/error_segments.csv')
            body+='<div class="panel"><h3>MAE в разных условиях</h3><div class="scroll">'+segments.to_html(index=False,escape=True,float_format=lambda x:f'{x:.2f}')+'</div></div><div class="panel"><h3>Какие признаки важны для прогноза</h3><img src="/importance.png" alt="Permutation importance на отложенных днях"><p>Перестановочная важность отражает чувствительность модели, а не причинный эффект. Связанные признаки могут делить важность.</p></div>'
            body+=f'<section class="panel"><h3>Готовый файл для Kaggle</h3><p>{v["test_rows"]} строк, столбцы id и «Количество аренд». Формат и соответствие шаблону проверены. Отправка на соревнование — вручную.</p><a class="button" href="/submission.csv">Скачать submission.csv</a></section><p class="muted">MAE измеряется в арендах за час. Например, прогноз 120 и факт 150 дают абсолютную ошибку 30. Число 120 — иллюстрация метрики, а не ожидаемый ответ для любых летних условий.</p>'
            return self.send(self.render(body,'/quality'))
        if path in ['/errors.png','/importance.png']:
            name=path[1:].replace('.png','_dark.png') if self.theme()=='dark' else path[1:]
            image=ROOT/'reports'/name
            if not image.exists():image=ROOT/'reports'/path[1:]
            return self.send(image.read_bytes(),content_type='image/png')
        return self.send(self.render('<h2>Страница не найдена</h2>'),404)

    def do_POST(self):
        path=urlparse(self.path).path
        try:
            size=int(self.headers.get('Content-Length','0'))
            if size>20*1024*1024:raise ValueError('Размер файла должен быть не больше 20 МБ.')
            raw=self.rfile.read(size)
            if path=='/example':
                key=parse_qs(raw.decode('utf-8')).get('key',[''])[0]
                example=next((x for x in json.loads((ROOT/'configs/example_scenarios.json').read_text()) if x['key']==key),None)
                if not example:raise ValueError('Выберите один из доступных примеров.')
                return self.send(self.render(hour_page(values=example['values'])))
            if path in ['/batch','/recommendations']:
                header=('Content-Type: '+self.headers.get('Content-Type','')+'\r\nMIME-Version: 1.0\r\n\r\n').encode()
                message=BytesParser(policy=policy.default).parsebytes(header+raw)
                if not message.is_multipart():raise ValueError('Выберите CSV-файл.')
                parts={part.get_param('name',header='content-disposition'):part.get_payload(decode=True) for part in message.iter_parts()}
                if not parts.get('csv'):raise ValueError('Выберите CSV-файл.')
                frame=pd.read_csv(io.BytesIO(parts['csv']),encoding='utf-8')
                if path=='/recommendations':
                    rows,summaries=recommend(frame,MODEL)
                    if parts.get('action')==b'download':
                        report=rows[['id',DAY,HOUR,OPEN,TARGET]]
                        return self.send(report.to_csv(index=False),content_type='text/csv; charset=utf-8',download='operator_forecast.csv')
                    return self.send(self.render(recommendations_page(rows=rows,summaries=summaries),'/recommendations'))
                result=predict_frame(frame,MODEL)
                if parts.get('action')==b'download':return self.send(result.to_csv(index=False),content_type='text/csv; charset=utf-8',download=True)
                preview='<section class="panel"><p>Проверено и рассчитано строк: '+str(len(result))+'</p><div class="scroll">'+result.head(20).to_html(index=False,escape=True)+'</div><p>Для скачивания выберите тот же файл и нажмите «Скачать прогнозы».</p></section>'
                return self.send(self.render(batch_page(preview),'/batch'))
            params={k:v[0] for k,v in parse_qs(raw.decode('utf-8')).items()}
            row={c:params.get(c,'') for c in DEFAULT}
            result=predict_frame(pd.DataFrame([row]),MODEL)[TARGET].iloc[0]
            if path=='/predict':
                return self.send(self.render(hour_page(values=row,prediction=result)))
            if path=='/scenarios':
                alt={**row,HOUR:params['alt_hour'],TEMP:params['alt_temp'],RAIN:params['alt_rain']}
                second=predict_frame(pd.DataFrame([alt]),MODEL)[TARGET].iloc[0]
                message=f'<section class="panel scenario-result"><div><small>ВАРИАНТ A</small><strong>{result:.1f}</strong></div><span>→</span><div><small>ВАРИАНТ B</small><strong>{second:.1f}</strong></div><div><small>РАЗНИЦА</small><strong>{second-result:+.1f}</strong></div></section>'
                return self.send(self.render(scenario_page(message,row,alt),'/scenarios'))
            return self.send(self.render('<h2>Страница не найдена</h2>'),404)
        except (ValueError,KeyError,UnicodeDecodeError,pd.errors.ParserError) as error:
            message='<p class="error">Не удалось обработать ввод: '+esc(error)+'</p>'
            values=locals().get('row',DEFAULT)
            body=batch_page(message) if path=='/batch' else recommendations_page(message) if path=='/recommendations' else scenario_page(message,values) if path=='/scenarios' else hour_page(message,values)
            return self.send(self.render(body,path if path in ['/batch','/scenarios','/recommendations'] else '/'),400)

def main():
    global MODEL
    parser=argparse.ArgumentParser();parser.add_argument('--host',default='0.0.0.0');parser.add_argument('--port',type=int,default=3000);args=parser.parse_args()
    MODEL=load_predictor();print(f'KezoBike HTTP on {args.host}:{args.port}',flush=True)
    ThreadingHTTPServer((args.host,args.port),Handler).serve_forever()

if __name__=='__main__':main()
