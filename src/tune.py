import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / 'data' / 'raw' / 'insurance.csv'
MODEL_DIR = ROOT / 'models'


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    r = np.corrcoef(y_test, y_pred)[0, 1]
    return {'RMSE': round(float(rmse), 4), 'R2': round(float(r2), 4), 'r': round(float(r), 4)}


def clean_params(params):
    # ubah objek estimator di parameter menjadi nama kelasnya agar bisa disimpan ke JSON
    out = {}
    for k, v in params.items():
        if hasattr(v, 'get_params'):
            v = type(v).__name__
        elif isinstance(v, (np.integer, np.floating)):
            v = v.item()
        out[k] = v
    return out


if __name__ == '__main__':
    # ===== preprocessing: SAMA PERSIS dengan train_baseline.py =====
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates().reset_index(drop=True)
    print('Jumlah data :', df.shape)

    df_enc = pd.get_dummies(df, columns=['sex', 'smoker', 'region'], drop_first=True)
    df_enc = df_enc.astype(float)

    df_X = df_enc.drop(['charges'], axis=1)
    df_y = df_enc['charges']
    features = list(df_X.columns)
    print('Fitur :', features)

    X = df_X.astype(float).values
    y = df_y.astype(float).values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # cross-validation hanya di data latih; data uji dipakai untuk evaluasi akhir saja
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {'R2': 'r2', 'RMSE': 'neg_root_mean_squared_error'}

    # ===== 1. BASELINE (parameter default) =====
    baseline_models = {
        'Linear Regression': LinearRegression(),
        'Decision Tree': DecisionTreeRegressor(random_state=42),
        'Random Forest': RandomForestRegressor(random_state=42),
    }
    metrics_baseline = {}
    print('\n=== BASELINE (default) ===')
    for name, model in baseline_models.items():
        model.fit(X_train, y_train)
        metrics_baseline[name] = evaluate(model, X_test, y_test)
        m = metrics_baseline[name]
        print(f"{name:18s} RMSE={m['RMSE']:.4f}  R2={m['R2']:.4f}  r={m['r']:.4f}")

    # ===== 2. HYPERPARAMETER TUNING =====
    # Linear Regression: hyperparameter-nya berupa jenis regularisasi (Ridge/Lasso/ElasticNet),
    # kekuatan regularisasi (alpha), dan fit_intercept. Scaling dibutuhkan agar penalti adil antar fitur.
    alphas = [0.001, 0.01, 0.1, 0.5, 1, 5, 10, 50, 100]
    lr_pipe = Pipeline([('scaler', StandardScaler()), ('reg', LinearRegression())])
    lr_grid = [
        {'reg': [LinearRegression()], 'reg__fit_intercept': [True, False], 'reg__positive': [False, True]},
        {'reg': [Ridge(random_state=42)], 'reg__alpha': alphas, 'reg__fit_intercept': [True, False]},
        {'reg': [Lasso(max_iter=50000, random_state=42)], 'reg__alpha': alphas + [500, 1000],
         'reg__fit_intercept': [True, False]},
        {'reg': [ElasticNet(max_iter=50000, random_state=42)], 'reg__alpha': alphas,
         'reg__l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9], 'reg__fit_intercept': [True, False]},
    ]

    dt_grid = {
        'max_depth': [None, 3, 4, 5, 6, 7, 8, 10, 12, 15],
        'min_samples_split': [2, 5, 10, 20, 40],
        'min_samples_leaf': [1, 2, 4, 8, 16, 30],
        'criterion': ['squared_error', 'friedman_mse', 'absolute_error'],
    }

    rf_dist = {
        'n_estimators': [100, 200, 300, 500],
        'max_depth': [None, 4, 5, 6, 7, 8, 10, 15],
        'min_samples_split': [2, 5, 10, 20],
        'min_samples_leaf': [1, 2, 4, 8, 16],
        'max_features': [1.0, 0.8, 0.6, 0.5, 'sqrt'],
        'bootstrap': [True, False],
    }

    searches = {
        'Linear Regression': GridSearchCV(lr_pipe, lr_grid, cv=cv, scoring=scoring, refit='R2', n_jobs=-1),
        'Decision Tree': GridSearchCV(DecisionTreeRegressor(random_state=42), dt_grid, cv=cv,
                                      scoring=scoring, refit='R2', n_jobs=-1),
        'Random Forest': RandomizedSearchCV(RandomForestRegressor(random_state=42), rf_dist, n_iter=80,
                                            cv=cv, scoring=scoring, refit='R2', n_jobs=-1, random_state=42),
    }

    metrics_tuned, best_params, cv_scores, tuned_models = {}, {}, {}, {}
    print('\n=== TUNING (5-fold CV di data latih) ===')
    for name, search in searches.items():
        t0 = time.time()
        search.fit(X_train, y_train)
        idx = search.best_index_
        cv_scores[name] = {
            'CV_R2': round(float(search.cv_results_['mean_test_R2'][idx]), 4),
            'CV_RMSE': round(float(-search.cv_results_['mean_test_RMSE'][idx]), 4),
            'n_kandidat': int(len(search.cv_results_['params'])),
        }
        best_params[name] = clean_params(search.best_params_)
        tuned_models[name] = search.best_estimator_
        metrics_tuned[name] = evaluate(search.best_estimator_, X_test, y_test)
        print(f'{name:18s} selesai {time.time() - t0:.1f}s  CV_R2={cv_scores[name]["CV_R2"]:.4f}')
        print('   parameter terbaik :', best_params[name])

    print('\n=== PERBANDINGAN DI DATA UJI ===')
    print(f"{'Model':18s} {'RMSE base':>11s} {'RMSE tuned':>11s} {'R2 base':>8s} {'R2 tuned':>9s}")
    for name in metrics_tuned:
        b, t = metrics_baseline[name], metrics_tuned[name]
        print(f"{name:18s} {b['RMSE']:11.2f} {t['RMSE']:11.2f} {b['R2']:8.4f} {t['R2']:9.4f}")

    # model terbaik dipilih berdasarkan R2 cross-validation (bukan data uji) agar tidak bocor
    best_name = max(cv_scores, key=lambda k: cv_scores[k]['CV_R2'])
    print('\nModel terbaik (berdasarkan CV R2) :', best_name)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(tuned_models[best_name], MODEL_DIR / 'asuransi_model.model')
    info = {
        'best_model': best_name,
        'features': features,
        'metrics': metrics_tuned,
        'metrics_baseline': metrics_baseline,
        'cv_scores': cv_scores,
        'best_params': best_params,
        'n_data': int(df.shape[0]),
        'n_train': int(X_train.shape[0]),
        'n_test': int(X_test.shape[0]),
        'avg_charges': round(float(df['charges'].mean()), 2),
        'smoker_pct': round(float((df['smoker'] == 'yes').mean() * 100), 2),
    }
    with open(MODEL_DIR / 'model_info.json', 'w') as f:
        json.dump(info, f, indent=4)
    print('Model hasil tuning disimpan ke models/asuransi_model.model dan models/model_info.json')
