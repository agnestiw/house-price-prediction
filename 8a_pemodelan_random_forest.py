"""
8a — Pemodelan Random Forest dengan GridSearchCV.

Menggunakan GridSearchCV (exhaustive) alih-alih RandomizedSearchCV
agar seluruh kombinasi parameter dinilai secara menyeluruh.
predict() langsung menghasilkan harga dalam Rupiah.

Versi teroptimasi (hasil identik dengan GridSearchCV standar):
- Jumlah proses paralel dibatasi sesuai CPU & RAM agar PC tidak hang/crash.
- Preprocessing tiap fold dihitung sekali saja (bukan 200x).
- n_estimators 300 dan 500 dievaluasi dengan warm_start: 300 pohon pertama
  dari hutan 500 pohon identik dengan hutan 300 pohon (random_state sama),
  sehingga 300 pohon tidak perlu dilatih ulang.
- Skor training (return_train_score) hanya dihitung jika SIMPAN_DETAIL=True.
- Hutan tiap fold langsung dibuang setelah dinilai sehingga RAM tetap rendah.
"""
import gc
import os
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ===========================================================================
# 1. KONFIGURASI
# ===========================================================================

SEED = 42
FOLDS = 5
N_BOOTSTRAP = 2000

SIMPAN_DETAIL = False

warnings.filterwarnings("ignore", message="The total space of parameters")


def _jumlah_worker_aman():
    """Jumlah proses paralel yang aman: maks. separuh core & ±1 GB RAM/worker."""
    worker = max(1, (os.cpu_count() or 2) // 2)

    try:
        import psutil

        ram_gb = psutil.virtual_memory().available / 1024 ** 3
        worker = min(worker, max(1, int(ram_gb // 1.0)))
    except ImportError:
        pass

    return worker


# Bisa di-override: RF_N_JOBS=2 python3 8a_pemodelan_random_forest.py
N_JOBS_SEARCH = int(os.environ.get("RF_N_JOBS", _jumlah_worker_aman()))
N_JOBS_REFIT = N_JOBS_SEARCH

INPUT_TRAIN = Path("output/data_train.csv")
INPUT_TEST = Path("output/data_test.csv")
OUT = Path("output/pemodelan")
DETAIL = OUT / "detail"

TARGET = "harga"

KOLOM_KATEGORIKAL = [
    "kecamatan",
    "Wilayah",
    "sertifikat",
    "KPR",
    "lebar jalan",
]

NAMA_MODEL = "Random Forest"
NAMA_FILE = "model_random_forest.pkl"


# ===========================================================================
# 2. FUNGSI BANTU
# ===========================================================================

def judul(teks):
    print("\n" + "=" * 75)
    print(teks)
    print("=" * 75)


def hitung_metrik(aktual, prediksi):
    aktual = np.asarray(aktual, dtype=float)
    prediksi = np.asarray(prediksi, dtype=float)

    if not np.isfinite(prediksi).all():
        raise ValueError("Prediksi mengandung NaN atau nilai tidak finite.")

    return {
        "R2": float(r2_score(aktual, prediksi)),
        "MAE": float(mean_absolute_error(aktual, prediksi)),
        "RMSE": float(np.sqrt(mean_squared_error(aktual, prediksi))),
        "MAPE": float(100 * mean_absolute_percentage_error(aktual, prediksi)),
    }


def tabel_prediksi(aktual, prediksi, fold=None):
    aktual = np.asarray(aktual, dtype=float)
    prediksi = np.asarray(prediksi, dtype=float)

    hasil = pd.DataFrame({
        "aktual": aktual,
        "prediksi": prediksi,
        "residual": aktual - prediksi,
        "error_absolut": np.abs(aktual - prediksi),
        "error_kuadrat": np.square(aktual - prediksi),
        "error_persen": 100 * np.abs(aktual - prediksi) / aktual,
    })

    if fold is not None:
        hasil.insert(0, "fold", fold)

    return hasil


def interval_bootstrap_r2(aktual, prediksi, n=N_BOOTSTRAP, seed=SEED):
    """Interval kepercayaan 95% untuk R² data uji (resampling baris data uji)."""
    aktual = np.asarray(aktual, dtype=float)
    prediksi = np.asarray(prediksi, dtype=float)
    rng = np.random.default_rng(seed)
    nilai = []

    for _ in range(n):
        idx = rng.integers(0, len(aktual), len(aktual))
        nilai.append(r2_score(aktual[idx], prediksi[idx]))

    bawah, atas = np.percentile(nilai, [2.5, 97.5])
    return float(bawah), float(atas)


# ===========================================================================
# 3. PEMBACAAN DAN VALIDASI DATA
# ===========================================================================

def baca_data():
    train = pd.read_csv(INPUT_TRAIN)
    test = pd.read_csv(INPUT_TEST)

    wajib = {TARGET}

    for label, data in [("Training", train), ("Testing", test)]:
        hilang = wajib - set(data.columns)

        if hilang:
            raise ValueError(
                f"{label}: kolom wajib belum tersedia: {sorted(hilang)}. "
                "Jalankan ulang mapping, merge, preprocessing, dan data split."
            )

        if data.empty:
            raise ValueError(f"Data {label} kosong.")

        data[TARGET] = pd.to_numeric(data[TARGET], errors="raise")
        target = data[TARGET].to_numpy(dtype=float)

        if not np.isfinite(target).all() or (target <= 0).any():
            raise ValueError(
                f"{label}: harga harus positif, tidak kosong, dan finite."
            )

    features = [kol for kol in train.columns if kol != TARGET]

    fitur_test = [kol for kol in test.columns if kol != TARGET]

    if set(features) != set(fitur_test):
        raise ValueError(
            "Kolom fitur training dan testing tidak sama.\n"
            f"Hanya di training: {sorted(set(features) - set(fitur_test))}\n"
            f"Hanya di testing: {sorted(set(fitur_test) - set(features))}"
        )

    categorical = [kol for kol in KOLOM_KATEGORIKAL if kol in features]
    numeric = [kol for kol in features if kol not in categorical]

    for label, data in [("Training", train), ("Testing", test)]:
        for kol in features:
            try:
                data[kol] = pd.to_numeric(data[kol], errors="raise")
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{label}: kolom '{kol}' masih berisi teks. "
                    "Gunakan hasil preprocessing yang sudah di-encoding."
                ) from exc

            nilai = data[kol].to_numpy(dtype=float)

            if np.isinf(nilai).any():
                raise ValueError(
                    f"{label}: kolom '{kol}' mengandung infinity."
                )

    if len(train) < FOLDS:
        raise ValueError(
            f"Jumlah baris training harus minimal {FOLDS}."
        )

    return train, test, features, categorical, numeric


# ===========================================================================
# 4. KONFIGURASI MODEL DAN RUANG PARAMETER
# ===========================================================================

FITUR_TURUNAN = [
    "rasio_lb_lt",
    "luas_total",
    "estimasi_nilai_tanah",
    "total_kamar",
    "luas_per_lantai",
]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Menambahkan fitur turunan domain properti secara deterministik (tanpa leakage)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        lt = X["luas tanah"].astype(float)
        lb = X["luas bangunan"].astype(float)
        kt = X["kamar tidur"].astype(float)
        km = X["kamar mandi"].astype(float)
        ntz = X["Nilai Tanah Zona"].astype(float)
        jl = X["jumlah lantai"].astype(float)

        X["rasio_lb_lt"] = np.where(lt > 0, lb / lt, np.nan)
        X["luas_total"] = lt + lb
        X["estimasi_nilai_tanah"] = lt * ntz
        X["total_kamar"] = kt + km
        X["luas_per_lantai"] = np.where(jl > 0, lb / jl, lb)
        return X


def konfigurasi_model():
    estimator = RandomForestRegressor(
        random_state=SEED,
        n_jobs=1,
    )

    # GridSearchCV mencoba seluruh kombinasi (exhaustive search) pada dua rezim:
    # 1. bootstrap=True dengan subsampling baris (max_samples=0.85)
    # 2. bootstrap=False (seluruh sampel latih masuk ke tiap pohon agar rumah bernilai
    #    tinggi tidak terlewat 36.8% out-of-bag) dipadukan dekorrelasi fitur kuat
    #    (max_features=0.2 - 0.35) dan pohon dalam (max_depth=None, min_samples_leaf=1).
    param_grid = [
        {
            "bootstrap": [True],
            "n_estimators": [300, 500],
            "max_depth": [20, None],
            "min_samples_leaf": [1, 2],
            "max_features": [0.2, 0.35],
            "max_samples": [0.85],
        },
        {
            "bootstrap": [False],
            "n_estimators": [300, 500],
            "max_depth": [20, None],
            "min_samples_leaf": [1, 2],
            "max_features": [0.2, 0.3, 0.35],
        },
    ]

    return estimator, param_grid


def konfigurasi_baseline():
    return RandomForestRegressor(random_state=SEED, n_jobs=1)


# ===========================================================================
# 4b. GRID SEARCH HEMAT MEMORI (HASIL IDENTIK DENGAN GridSearchCV)
# ===========================================================================

def _evaluasi_kandidat(X_tr, y_tr, X_va, y_va, params_dasar, daftar_n,
                       hitung_train):
    """Melatih satu konfigurasi pada satu fold untuk semua n_estimators.

    warm_start menambah pohon secara bertahap; pohon ke-1..300 identik dengan
    hutan 300 pohon yang dilatih dari nol (random_state sama).
    """
    model = RandomForestRegressor(
        random_state=SEED, n_jobs=1, warm_start=True, **params_dasar,
    )
    hasil = {}

    for n in sorted(daftar_n):
        mulai = time.perf_counter()
        model.set_params(n_estimators=n)
        model.fit(X_tr, y_tr)
        waktu_fit = time.perf_counter() - mulai

        mulai = time.perf_counter()
        skor_test = r2_score(y_va, model.predict(X_va))
        waktu_skor = time.perf_counter() - mulai

        skor_train = (
            r2_score(y_tr, model.predict(X_tr)) if hitung_train else np.nan
        )
        hasil[n] = (skor_test, skor_train, waktu_fit, waktu_skor)

    del model
    gc.collect()
    return hasil


def grid_search_hemat(pipeline_pre, X, y, cv_splits, parameter_space,
                      n_jobs, hitung_train=False):
    """Setara GridSearchCV(scoring='r2', refit=False) untuk pipeline RF.

    Mengembalikan (best_params, best_score, cv_results) dengan urutan kandidat,
    ranking, dan tie-breaking yang sama persis dengan GridSearchCV.
    """
    kandidat = list(ParameterGrid(parameter_space))
    kunci_n = "model__n_estimators"

    # Kelompokkan kandidat yang hanya berbeda pada n_estimators.
    grup = {}

    for i, params in enumerate(kandidat):
        dasar = tuple(sorted(
            (k, v) for k, v in params.items() if k != kunci_n
        ))
        grup.setdefault(dasar, []).append((i, params[kunci_n]))

    # Preprocessing per fold cukup dihitung sekali.
    data_fold = []

    for idx_train, idx_valid in cv_splits:
        pre = clone(pipeline_pre)
        X_tr = pre.fit_transform(X.iloc[idx_train], y.iloc[idx_train])
        X_va = pre.transform(X.iloc[idx_valid])
        data_fold.append(
            (X_tr, y.iloc[idx_train], X_va, y.iloc[idx_valid])
        )

    tugas = [
        (f, dasar)
        for f in range(len(cv_splits))
        for dasar in grup
    ]

    keluaran = Parallel(n_jobs=n_jobs, pre_dispatch="n_jobs")(
        delayed(_evaluasi_kandidat)(
            *data_fold[f],
            {k.replace("model__", ""): v for k, v in dasar},
            [n for _, n in grup[dasar]],
            hitung_train,
        )
        for f, dasar in tugas
    )

    n_kand, n_fold = len(kandidat), len(cv_splits)
    test = np.full((n_kand, n_fold), np.nan)
    train = np.full((n_kand, n_fold), np.nan)
    t_fit = np.full((n_kand, n_fold), np.nan)
    t_skor = np.full((n_kand, n_fold), np.nan)

    for (f, dasar), hasil in zip(tugas, keluaran):
        for i, n in grup[dasar]:
            test[i, f], train[i, f], t_fit[i, f], t_skor[i, f] = hasil[n]

    del data_fold, keluaran
    gc.collect()

    # Ranking persis seperti GridSearchCV._format_results.
    rata_test = np.average(test, axis=1)
    rank = rankdata(-rata_test, method="min").astype(np.int32, copy=False)
    best_index = int(rank.argmin())

    cv_results = {
        "mean_fit_time": t_fit.mean(axis=1),
        "std_fit_time": t_fit.std(axis=1),
        "mean_score_time": t_skor.mean(axis=1),
        "std_score_time": t_skor.std(axis=1),
    }
    semua_kunci = sorted({k for p in kandidat for k in p})

    for k in semua_kunci:
        cv_results[f"param_{k}"] = [p.get(k) for p in kandidat]

    cv_results["params"] = kandidat

    for f in range(n_fold):
        cv_results[f"split{f}_test_score"] = test[:, f]

    cv_results["mean_test_score"] = rata_test
    cv_results["std_test_score"] = test.std(axis=1)
    cv_results["rank_test_score"] = rank

    if hitung_train:
        for f in range(n_fold):
            cv_results[f"split{f}_train_score"] = train[:, f]

        cv_results["mean_train_score"] = np.average(train, axis=1)
        cv_results["std_train_score"] = train.std(axis=1)

    return kandidat[best_index], rata_test[best_index], cv_results


# ===========================================================================
# 5. PROSES UTAMA
# ===========================================================================

def main():
    OUT.mkdir(parents=True, exist_ok=True)

    if SIMPAN_DETAIL:
        DETAIL.mkdir(parents=True, exist_ok=True)

    train, test, features, categorical, numeric = baca_data()

    X = train[features].copy()
    y = train[TARGET].copy()

    Xt = test[features].copy()
    yt = test[TARGET].copy()

    judul(f"DATA DAN FITUR — {NAMA_MODEL}")

    print(f"Training : {len(train):,} baris")
    print(f"Testing  : {len(test):,} baris")
    print(f"Fitur    : {len(features)}")
    print(f"Kategori : {categorical}")
    print(f"Numerik  : {numeric}")
    print(f"Metode   : GridSearchCV (exhaustive)")
    print(f"Evaluasi : {FOLDS}-fold KFold CV")
    print("Target   : harga langsung dalam Rupiah (tanpa log1p untuk menghindari bias Jensen pada RF)")

    numeric_fe = numeric + FITUR_TURUNAN

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median", add_indicator=True),
                numeric_fe,
            ),
            (
                "cat",
                Pipeline([
                    ("fill", SimpleImputer(strategy="most_frequent")),
                    ("encode", OneHotEncoder(
                        handle_unknown="ignore", sparse_output=False)),
                ]),
                categorical,
            ),
        ],
        remainder="drop",
    )

    cv_splits = list(
        KFold(n_splits=FOLDS, shuffle=True, random_state=SEED).split(X, y)
    )

    fold_assignment = np.zeros(len(train), dtype=int)

    for fold, (_, idx_valid) in enumerate(cv_splits, start=1):
        fold_assignment[idx_valid] = fold

    if SIMPAN_DETAIL:
        pd.DataFrame({
            "harga": y.to_numpy(),
            "fold": fold_assignment,
        }).to_csv(DETAIL / "pembagian_fold_rf.csv", index=False)

    estimator, param_grid = konfigurasi_model()

    pipeline = Pipeline([
        ("fe", FeatureEngineer()),
        ("pre", clone(preprocessor)),
        ("model", estimator),
    ])

    if isinstance(param_grid, list):
        parameter_space = [
            {f"model__{key}": values for key, values in grid.items()}
            for grid in param_grid
        ]
        total_kombinasi = sum(
            int(np.prod([len(v) for v in grid.values()]))
            for grid in param_grid
        )
    else:
        parameter_space = {
            f"model__{key}": values
            for key, values in param_grid.items()
        }
        total_kombinasi = int(np.prod([len(v) for v in param_grid.values()]))
    print(f"Total kombinasi GridSearchCV: {total_kombinasi}")

    # -------------------------------------------------------------------
    # A. TUNING HYPERPARAMETER PADA SELURUH DATA TRAINING
    # -------------------------------------------------------------------

    judul(f"TUNING GRIDSEARCHCV — {NAMA_MODEL}")

    print(
        f"GridSearchCV ({total_kombinasi} kombinasi × {FOLDS} fold) "
        "pada seluruh data training...",
        flush=True,
    )

    best_params, best_score, cv_results = grid_search_hemat(
        pipeline_pre=Pipeline(pipeline.steps[:-1]),
        X=X,
        y=y,
        cv_splits=cv_splits,
        parameter_space=parameter_space,
        n_jobs=N_JOBS_SEARCH,
        hitung_train=SIMPAN_DETAIL,
    )

    # Tutup worker paralel agar RAM-nya dilepas sebelum refit.
    try:
        from joblib.externals.loky import get_reusable_executor
        get_reusable_executor().shutdown(wait=True)
    except Exception:
        pass
    gc.collect()

    # Refit pada seluruh data training (setara refit=True GridSearchCV).
    # Pohon dibangun paralel (thread) lalu n_jobs dikembalikan ke 1;
    # hasil pohon identik karena tiap pohon memakai random_state sendiri.
    model = clone(pipeline).set_params(**best_params)
    model.set_params(model__n_jobs=N_JOBS_REFIT)
    model.fit(X, y)
    model.set_params(model__n_jobs=1)

    print("\nParameter terbaik:")

    for key, value in best_params.items():
        nama_parameter = key.replace("model__", "")
        print(f"  {nama_parameter:<20}: {value}")

    print(
        f"R² CV terbaik untuk pemilihan parameter final: "
        f"{best_score:.4f}"
    )

    if SIMPAN_DETAIL:
        pd.DataFrame(cv_results).to_csv(
            DETAIL / f"{NAMA_MODEL}_tuning.csv", index=False,
        )
    del cv_results

    # -------------------------------------------------------------------
    # C. SIMPAN MODEL
    # -------------------------------------------------------------------

    bundle = {
        "model": model,
        "nama_model": NAMA_MODEL,
        "fitur": features,
        "fitur_kategorikal": categorical,
        "fitur_numerik": numeric,
        "encoding_fitur_baru": {},
        "log_target": False,
        "target_transform_internal": "none",
        "input": "fitur hasil preprocessing dan encoding sebelum normalisasi",
        "output": "harga dalam Rupiah",
        "parameter_terbaik": best_params,
        "metode_tuning": "GridSearchCV (exhaustive)",
        "seed": SEED,
    }

    model_path = OUT / NAMA_FILE

    joblib.dump(bundle, model_path)

    loaded = joblib.load(model_path)
    contoh_input = X.head(5)

    np.testing.assert_allclose(
        loaded["model"].predict(contoh_input),
        model.predict(contoh_input),
    )
    del loaded  # lepas salinan model (±300 MB) dari RAM
    gc.collect()

    print(f"Model tersimpan dan diverifikasi: {model_path}", flush=True)

    # -------------------------------------------------------------------
    # D. EVALUASI MODEL FINAL (DATA TESTING)
    # -------------------------------------------------------------------

    judul(f"EVALUASI — {NAMA_MODEL}")

    pred_test = model.predict(Xt)
    uji_row = {
        "Model": NAMA_MODEL,
        "Data": "Testing",
        **hitung_metrik(yt, pred_test),
    }

    evaluation = pd.DataFrame([uji_row])

    print(evaluation.to_string(
        index=False, float_format=lambda v: f"{v:.6f}",
    ))

    # -------------------------------------------------------------------
    # E. SIMPAN RINGKASAN
    # -------------------------------------------------------------------

    evaluation.to_csv(
        OUT / "hasil_evaluasi_random_forest.csv", index=False,
    )

    print(f"\nR² Testing : {uji_row['R2']:.6f}")
    print(f"File model : {model_path}")
    print("Gunakan bundle['model'].predict(data_input) → harga dalam Rupiah.")


if __name__ == "__main__":
    main()
