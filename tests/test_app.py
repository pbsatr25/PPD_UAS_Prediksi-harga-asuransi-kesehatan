import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'app'))
from asuransi_api import app, info  # noqa: E402

FEATURE_ORDER = ['age', 'bmi', 'children', 'sex_male', 'smoker_yes',
                 'region_northwest', 'region_southeast', 'region_southwest']


@pytest.fixture
def client():
    app.config['TESTING'] = True
    return app.test_client()


def make_form(**override):
    form = dict(age=30, sex='male', bmi=25.0, children=1, smoker='no', region='northeast')
    form.update(override)
    return form


def test_feature_order_matches_training():
    # urutan fitur di API ditulis manual, harus sama dengan hasil training
    assert info['features'] == FEATURE_ORDER


def test_dashboard(client):
    r = client.get('/asuransi/')
    assert r.status_code == 200
    assert info['best_model'] in r.get_data(as_text=True)


def test_prediction(client):
    r = client.post('/asuransi/result/', data=make_form())
    assert r.status_code == 200
    assert 'Estimasi Biaya Asuransi' in r.get_data(as_text=True)


def test_smoker_costs_more(client):
    # sanity check: perokok seharusnya diprediksi lebih mahal
    def price(smoker):
        html = client.post('/asuransi/result/', data=make_form(smoker=smoker)).get_data(as_text=True)
        text = html.split('class="price">$')[1].split('<')[0]
        return float(text.replace(',', ''))

    assert price('yes') > price('no')



def test_root_redirect(client):
    r = client.get('/')
    assert r.status_code == 302
    assert r.headers['Location'].endswith('/asuransi/')


def test_invalid_input(client):
    # input kosong / di luar rentang tidak boleh membuat server error 500
    assert client.post('/asuransi/result/', data=make_form(bmi='')).status_code == 400
    assert client.post('/asuransi/result/', data=make_form(age=500)).status_code == 400
    assert client.post('/asuransi/result/', data=make_form(region='mars')).status_code == 400
