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

# urutan fitur sama dengan hasil get_dummies saat training:
# age, bmi, children, sex_male, smoker_yes, region_northwest, region_southeast, region_southwest

# batas input yang diterima (sesuai rentang wajar data)
SEX = ('male', 'female')
SMOKER = ('yes', 'no')
REGION = ('northeast', 'northwest', 'southeast', 'southwest')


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

    # ubah input menjadi format fitur yang sama dengan saat training
    data = [
        float(age),
        float(bmi),
        float(children),
        1.0 if sex == 'male' else 0.0,
        1.0 if smoker == 'yes' else 0.0,
        1.0 if region == 'northwest' else 0.0,
        1.0 if region == 'southeast' else 0.0,
        1.0 if region == 'southwest' else 0.0,
    ]
    X_input = np.array([data])

    # prediksi biaya asuransi
    pred = float(model.predict(X_input)[0])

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
                           region=region, prediction=f'{pred:,.2f}')


if __name__ == '__main__':
    # PORT diisi otomatis oleh hosting (Render); di laptop default 5000
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)),
            debug=os.environ.get('FLASK_DEBUG') == '1')