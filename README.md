# Prediksi Biaya Asuransi Kesehatan

Model machine learning untuk memprediksi biaya asuransi kesehatan (`charges`) berdasarkan umur, jenis kelamin, BMI, jumlah anak, status perokok, dan wilayah. Model dideploy sebagai aplikasi web Flask.

Studi kasus mengacu pada paper IEEE *"Estimating Medical Insurance Cost using Linear Regression with HyperParameterization, Decision Tree and Random Forest Models"*. Tiga model dibandingkan: Linear Regression, Decision Tree, dan Random Forest, masing-masing sebelum dan sesudah hyperparameter tuning.

## Hasil

Evaluasi pada data uji (402 data, split 70/30, `random_state=42`):

| Model | RMSE Default | RMSE Tuning | R² Default | R² Tuning |
|---|---|---|---|---|
| Linear Regression | 6240.21 | 6282.58 | 0.7724 | 0.7693 |
| Decision Tree | 6203.96 | 4680.41 | 0.7751 | 0.8720 |
| **Random Forest** | 4840.40 | **4638.49** | 0.8631 | **0.8743** |

Model yang dipakai aplikasi adalah **Random Forest hasil tuning**. Model ini dipilih berdasarkan R² 5-fold cross-validation di data latih, bukan berdasarkan data uji. Parameter terbaik dan skor CV tersimpan di [models/model_info.json](models/model_info.json).

## Struktur Folder

```
.
├── app/                        # Deployment: aplikasi web Flask
│   ├── asuransi_api.py
│   ├── templates/
│   └── static/
├── data/raw/insurance.csv      # Dataset (1338 baris, 7 kolom)
├── models/                     # Hasil training (dibaca langsung oleh app/)
│   ├── asuransi_model.model    # Model hasil tuning (dipakai aplikasi)
│   ├── model_info.json         # Metrik, parameter terbaik, statistik dashboard
│   └── model_info_baseline.json
├── src/                        # Training
│   ├── train_baseline.py       # 3 model dengan parameter default
│   └── tune.py                 # Hyperparameter tuning (GridSearchCV / RandomizedSearchCV)
├── tests/test_app.py           # Pengujian otomatis (pytest)
├── .github/workflows/ci.yml    # CI: menjalankan test setiap push / pull request
├── requirements.txt
└── requirements-dev.txt
```

## Instalasi

Butuh Python 3.13.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements-dev.txt
```

## Cara Menjalankan

Semua perintah dijalankan dari root project.

```bash
# 1. (opsional) training ulang model baseline -> models/*_baseline.*
python src/train_baseline.py

# 2. (opsional) tuning ulang model -> models/asuransi_model.model + models/model_info.json
python src/tune.py

# 3. jalankan aplikasi web
python app/asuransi_api.py
```

Buka http://127.0.0.1:5000/asuransi/

Model hasil tuning sudah ikut di repository, jadi langkah 1 dan 2 hanya diperlukan kalau ingin melatih ulang.

## Pengujian

```bash
pytest -v
```

Test memeriksa bahwa urutan fitur API sama dengan saat training, dashboard dan halaman prediksi bisa diakses, dan perokok diprediksi lebih mahal daripada bukan perokok.

## Alur Pengembangan

- **Branch**
  - `main`: versi stabil, hanya menerima merge dari `develop`.
  - `develop`: tempat integrasi fitur.
  - `feature/<nama>`, `fix/<nama>`: satu branch untuk satu perubahan, dibuat dari `develop`.
- **Commit** memakai format [Conventional Commits](https://www.conventionalcommits.org/), misalnya `feat: tambah tuning Random Forest`, `fix: path model di Flask`, `docs: update README`.
- **Pull request** ke `develop` harus lolos CI (`pytest`) sebelum di-merge.
- Setiap kali model dilatih ulang, `models/asuransi_model.model` dan `models/model_info.json` di-commit bersama perubahan kodenya.

## Dataset

[Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance) (Kaggle).

---
Praktikum Penambangan Data — UAS
