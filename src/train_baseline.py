import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / 'data' / 'raw' / 'insurance.csv'
MODEL_DIR = ROOT / 'models'

if __name__ == '__main__':
    # baca dataset dan hapus data duplikat
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates().reset_index(drop=True)
    print('Jumlah data :', df.shape)

    # one-hot encoding kolom kategorikal (sama seperti di Colab)
    df_enc = pd.get_dummies(df, columns=['sex', 'smoker', 'region'], drop_first=True)
    df_enc = df_enc.astype(float)

    # pisahkan fitur dan target
    df_X = df_enc.drop(['charges'], axis=1)
    df_y = df_enc['charges']
    features = list(df_X.columns)
    print('Fitur :', features)

    X = df_X.astype(float).values
    y = df_y.astype(float).values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    models = {
        'Linear Regression': LinearRegression(),
        'Decision Tree': DecisionTreeRegressor(random_state=42),
        'Random Forest': RandomForestRegressor(random_state=42),
    }

    # training dan evaluasi ketiga model
    metrics = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        r = np.corrcoef(y_test, y_pred)[0, 1]
        metrics[name] = {'RMSE': round(float(rmse), 4), 'R2': round(float(r2), 4), 'r': round(float(r), 4)}
        print(f'{name:18s} RMSE={rmse:.4f}  R2={r2:.4f}  r={r:.4f}')

    # pilih model terbaik berdasarkan R2
    best_name = max(metrics, key=lambda k: metrics[k]['R2'])
    print('Model terbaik :', best_name)

    # simpan model baseline (TIDAK menimpa model hasil tuning yang dipakai aplikasi)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(models[best_name], MODEL_DIR / 'asuransi_model_baseline.model')
    info = {
        'best_model': best_name,
        'features': features,
        'metrics': metrics,
        'n_data': int(df.shape[0]),
        'n_train': int(X_train.shape[0]),
        'n_test': int(X_test.shape[0]),
        'avg_charges': round(float(df['charges'].mean()), 2),
        'smoker_pct': round(float((df['smoker'] == 'yes').mean() * 100), 2),
    }
    with open(MODEL_DIR / 'model_info_baseline.json', 'w') as f:
        json.dump(info, f, indent=4)
    print('Model disimpan ke models/asuransi_model_baseline.model dan models/model_info_baseline.json')