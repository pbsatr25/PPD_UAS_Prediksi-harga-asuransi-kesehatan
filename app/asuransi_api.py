import json
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, request, render_template

MODEL_DIR = Path(__file__).resolve().parent.parent / 'models'

app = Flask(__name__)

# load model dan info hasil training (sekali saat server dinyalakan)
model = joblib.load(MODEL_DIR / 'asuransi_model.model')
with open(MODEL_DIR / 'model_info.json') as f:
    info = json.load(f)

# urutan fitur sama dengan hasil get_dummies saat training:
# age, bmi, children, sex_male, smoker_yes, region_northwest, region_southeast, region_southwest


# halaman dashboard + form input
@app.route('/asuransi/')
def index():
    return render_template('index.html', info=info)


# endpoint prediksi
@app.route('/asuransi/result/', methods=['POST'])
def prediction_result():
    # menerima data dari form
    age = request.form.get('age')
    sex = request.form.get('sex')
    bmi = request.form.get('bmi')
    children = request.form.get('children')
    smoker = request.form.get('smoker')
    region = request.form.get('region')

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
    b = float(bmi)
    if b < 18.5:
        bmi_cat = 'Underweight'
    elif b < 25:
        bmi_cat = 'Normal'
    elif b < 30:
        bmi_cat = 'Overweight'
    else:
        bmi_cat = 'Obesitas'

    return render_template('result.html', info=info, age=age, sex=sex, bmi=bmi,
                           bmi_cat=bmi_cat, children=children, smoker=smoker,
                           region=region, prediction=f'{pred:,.2f}')


if __name__ == '__main__':
    #app.run(host='127.0.0.1', port='5001')
    app.run(debug=True)