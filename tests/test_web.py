import io
import threading
from urllib.parse import urlencode
from urllib.request import Request,urlopen
from urllib.error import HTTPError
import numpy as np
import pandas as pd
import pytest
from src import web
from src.pipeline import ROOT,TARGET,load_predictor,predict_frame

@pytest.fixture(scope='module')
def address():
    web.MODEL=load_predictor()
    server=web.HTTPServer(('127.0.0.1',0),web.Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    yield f'http://127.0.0.1:{server.server_port}'
    server.shutdown();server.server_close();thread.join()

def test_plain_html_and_prediction(address):
    with urlopen(address) as r:
        markup=r.read().decode();assert r.status==200
        # A complete server-rendered form remains available without the optional theme script.
        assert 'method="post"' in markup and 'Рассчитать спрос' in markup
    body=urlencode(web.DEFAULT).encode()
    with urlopen(Request(address+'/predict',data=body)) as r:
        markup=r.read().decode()
    expected=predict_frame(pd.DataFrame([web.DEFAULT]))[TARGET].iloc[0]
    assert f'{expected:.1f}' in markup
    bad={**web.DEFAULT,'Час':99}
    with pytest.raises(HTTPError) as error:urlopen(Request(address+'/predict',data=urlencode(bad).encode()))
    assert error.value.code==400
    assert 'Час' in error.value.read().decode()

def test_http_batch_matches_shared_pipeline(address):
    data=pd.read_csv(ROOT/'data/test.csv').head(4)
    boundary='bikepulse-test-boundary'
    payload=(f'--{boundary}\r\nContent-Disposition: form-data; name="action"\r\n\r\ndownload\r\n--{boundary}\r\nContent-Disposition: form-data; name="csv"; filename="input.csv"\r\nContent-Type: text/csv\r\n\r\n'+data.to_csv(index=False)+f'\r\n--{boundary}--\r\n').encode()
    request=Request(address+'/batch',data=payload,headers={'Content-Type':f'multipart/form-data; boundary={boundary}'})
    with urlopen(request) as r:
        assert 'attachment' in r.headers['Content-Disposition'];result=pd.read_csv(io.BytesIO(r.read()))
    np.testing.assert_array_equal(result.id,data.id)
    np.testing.assert_allclose(result[TARGET],predict_frame(data)[TARGET],rtol=0,atol=1e-9)

def test_operator_page_demo_and_kaggle_download(address):
    with urlopen(address+'/recommendations?demo=1') as r:
        markup=r.read().decode();assert r.status==200
    assert 'Демонстрация на 24 часах' in markup
    assert 'Загружено 24 из 24 часов' in markup
    assert 'Часы повышенного внимания' in markup
    assert 'пропуски' not in markup  # full day needs no missing-hours warning
    assert 'необходимое число велосипедов' in markup
    with urlopen(address+'/submission.csv') as r:
        assert 'submission.csv' in r.headers['Content-Disposition'];sub=pd.read_csv(io.BytesIO(r.read()))
    sample=pd.read_csv(ROOT/'data/sample_submission.csv')
    assert list(sub)==list(sample) and len(sub)==1320
    np.testing.assert_array_equal(sub.id,sample.id)

def test_scenario_preserves_the_actual_alternative(address):
    body=urlencode({**web.DEFAULT,'alt_hour':7,'alt_temp':25,'alt_rain':1.5}).encode()
    with urlopen(Request(address+'/scenarios',data=body)) as r:markup=r.read().decode()
    assert 'name="alt_hour" min="0" max="23" step="1" value="7"' in markup
    assert 'name="alt_temp" min="-60" max="60" step="any" value="25"' in markup
    assert 'name="alt_rain" min="0" max="300" step="any" value="1.5"' in markup

def test_theme_default_persistence_and_prediction_parity(address):
    from http.cookiejar import CookieJar
    from urllib.request import build_opener,HTTPCookieProcessor
    browser=build_opener(HTTPCookieProcessor(CookieJar()))
    with browser.open(address) as r:assert 'data-theme="dark"' in r.read().decode()
    with browser.open(address+'/theme?value=light&next=/recommendations?demo=1') as r:
        markup=r.read().decode();assert 'data-theme="light"' in markup
        assert 'Демонстрация на 24 часах' in markup
    for route in ['/','/batch','/quality']:
        with browser.open(address+route) as r:assert 'data-theme="light"' in r.read().decode()
    payload=urlencode(web.DEFAULT).encode()
    with browser.open(Request(address+'/predict',data=payload)) as r:light=r.read().decode()
    with browser.open(address+'/theme?value=dark&next=/') as r:assert 'data-theme="dark"' in r.read().decode()
    with browser.open(Request(address+'/predict',data=payload)) as r:dark=r.read().decode()
    expected=predict_frame(pd.DataFrame([web.DEFAULT]))[TARGET].iloc[0]
    assert f'{expected:.1f}' in light and f'{expected:.1f}' in dark
    assert 'data-theme="light"' in light and 'data-theme="dark"' in dark

def test_theme_without_cookies_across_redirect_links_forms_and_charts(address):
    # urlopen has no cookie jar: each request deliberately forgets Set-Cookie.
    with urlopen(address+'/theme?value=light&next=/recommendations?demo=1') as r:
        markup=r.read().decode();assert 'theme=light' in r.url
    assert 'data-theme="light"' in markup
    assert '/batch?theme=light' in markup
    assert '/recommendations?theme=light' in markup
    with urlopen(address+'/batch?theme=light') as r:assert 'data-theme="light"' in r.read().decode()
    with urlopen(address+'/?theme=light') as r:
        markup=r.read().decode();assert 'action="/predict?theme=light"' in markup
    with urlopen(Request(address+'/predict?theme=light',data=urlencode(web.DEFAULT).encode())) as r:
        markup=r.read().decode();assert 'data-theme="light"' in markup
    expected=predict_frame(pd.DataFrame([web.DEFAULT]))[TARGET].iloc[0]
    assert f'{expected:.1f}' in markup
    with urlopen(address+'/errors.png?theme=light') as r:light=r.read()
    with urlopen(address+'/errors.png?theme=dark') as r:dark=r.read()
    assert light==(ROOT/'reports/errors.png').read_bytes()
    assert dark==(ROOT/'reports/errors_dark.png').read_bytes()

def test_examples_work_without_javascript_and_scenario_link_preserves_input(address):
    import json
    examples=json.loads((ROOT/'configs/example_scenarios.json').read_text())
    for example in examples:
        with urlopen(address+'/example?key='+example['key']) as r:
            markup=r.read().decode();assert r.status==200
        assert f'name="Температура воздуха, °C" value="{example["values"]["Температура воздуха, °C"]}"' in markup
    values={**web.DEFAULT,'Час':20,'Температура воздуха, °C':23.5}
    with urlopen(Request(address+'/predict',data=urlencode(values).encode())) as r:
        markup=r.read().decode()
    from html.parser import HTMLParser
    class Links(HTMLParser):
        target=None
        def handle_starttag(self,tag,attrs):
            a=dict(attrs)
            if tag=='a' and a.get('class')=='result-compare':self.target=a['href']
    links=Links();links.feed(markup)
    with urlopen(address+links.target) as r:scenario=r.read().decode()
    assert 'name="Час" value="20"' in scenario
    assert 'name="Температура воздуха, °C" value="23.5"' in scenario
