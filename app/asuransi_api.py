import os
import json
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, request, render_template, redirect, url_for

MODEL_DIR = Path(__file__).resolve().parent.parent / 'models'

app = Flask(__name__)

# load model dan info hasil training (sekali saat server dinyalakan)
model = joblib.load(MODEL_DIR / 'asuransi_model.model')
with open(MODEL_DIR / 'model_info.json') as f:
    info = json.load(f)

# faktor paling berpengaruh untuk dashboard; 3 kolom dummy wilayah digabung jadi satu.
# Linear Regression (pipeline) tidak punya feature_importances_, jadi daftarnya kosong.
LABELS = {'age': 'Umur', 'bmi': 'BMI', 'children': 'Jumlah anak',
          'sex_male': 'Jenis kelamin', 'smoker_yes': 'Status perokok'}
importance = {}
for feat, val in zip(info['features'], getattr(model, 'feature_importances_', [])):
    label = LABELS.get(feat, 'Wilayah')
    importance[label] = importance.get(label, 0) + float(val)
info['importance'] = sorted(importance.items(), key=lambda kv: -kv[1])

# urutan fitur sama dengan hasil get_dummies saat training:
# age, bmi, children, sex_male, smoker_yes, region_northwest, region_southeast, region_southwest

# batas input yang diterima (sesuai rentang wajar data)
SEX = ('male', 'female')
SMOKER = ('yes', 'no')
REGION = ('northeast', 'northwest', 'southeast', 'southwest')


def to_features(age, bmi, children, sex, smoker, region):
    # urutan harus sama dengan info['features'] hasil training (dicek di tests)
    return [
        float(age),
        float(bmi),
        float(children),
        1.0 if sex == 'male' else 0.0,
        1.0 if smoker == 'yes' else 0.0,
        1.0 if region == 'northwest' else 0.0,
        1.0 if region == 'southeast' else 0.0,
        1.0 if region == 'southwest' else 0.0,
    ]


# halaman utama diarahkan ke dashboard
@app.route('/')
def home():
    return redirect(url_for('index'))


# halaman dashboard + form input
@app.route('/asuransi/')
def index():
    return render_template('index.html', info=info)


# endpoint prediksi
@app.route('/asuransi/result/', methods=['POST'])
def prediction_result():
    # menerima dan memvalidasi data dari form
    try:
        age = int(request.form.get('age', ''))
        bmi = float(request.form.get('bmi', ''))
        children = int(request.form.get('children', ''))
    except ValueError:
        return render_template('index.html', info=info,
                               error='Umur, BMI, dan jumlah anak harus berupa angka.'), 400
    sex = request.form.get('sex')
    smoker = request.form.get('smoker')
    region = request.form.get('region')

    if not (18 <= age <= 100 and 10 <= bmi <= 60 and 0 <= children <= 10) \
            or sex not in SEX or smoker not in SMOKER or region not in REGION:
        return render_template('index.html', info=info,
                               error='Input di luar rentang yang valid.'), 400

    # simulasi "bagaimana jika": ubah satu faktor yang bisa dikendalikan user, sisanya tetap
    base = dict(age=age, bmi=bmi, children=children, sex=sex, smoker=smoker, region=region)
    what_if = []
    if smoker == 'yes':
        what_if.append(('Berhenti merokok', {**base, 'smoker': 'no'}))
    if bmi >= 25:
        what_if.append(('BMI turun ke 24.9 (normal)', {**base, 'bmi': 24.9}))
    if len(what_if) == 2:
        what_if.append(('Berhenti merokok + BMI normal', {**base, 'smoker': 'no', 'bmi': 24.9}))

    # semua skenario diprediksi sekaligus; baris pertama = input asli
    X = np.array([to_features(**base)] + [to_features(**p) for _, p in what_if])
    preds = model.predict(X)
    pred = float(preds[0])
    scenarios = [{'label': label, 'cost': float(c), 'saving': pred - float(c)}
                 for (label, _), c in zip(what_if, preds[1:])]

    # rentang prediksi dari sebaran pohon Random Forest (model lain tidak punya estimators_)
    # shortcut: ini sebaran antar-pohon, bukan prediction interval terkalibrasi; pakai conformal/quantile forest kalau butuh jaminan cakupan
    pred_range = None
    if hasattr(model, 'estimators_'):
        tree_preds = [t.predict(X[:1])[0] for t in model.estimators_]
        pred_range = [float(v) for v in np.percentile(tree_preds, [10, 90])]

    # kategori BMI untuk informasi tambahan
    if bmi < 18.5:
        bmi_cat = 'Underweight'
    elif bmi < 25:
        bmi_cat = 'Normal'
    elif bmi < 30:
        bmi_cat = 'Overweight'
    else:
        bmi_cat = 'Obesitas'

    return render_template('result.html', info=info, age=age, sex=sex, bmi=bmi,
                           bmi_cat=bmi_cat, children=children, smoker=smoker,
                           region=region, prediction=f'{pred:,.2f}', pred_value=pred,
                           pred_range=pred_range, n_trees=len(getattr(model, 'estimators_', [])),
                           scenarios=scenarios)


if __name__ == '__main__':
    # PORT diisi otomatis oleh hosting (Render); di laptop default 5000
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)),
            debug=os.environ.get('FLASK_DEBUG') == '1')