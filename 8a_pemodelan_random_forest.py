"""
8a — Pemodelan Random Forest dengan GridSearchCV.

Menggunakan GridSearchCV (exhaustive) alih-alih RandomizedSearchCV
agar seluruh kombinasi parameter dinilai secara menyeluruh.
predict() langsung menghasilkan harga dalam Rupiah.
"""
import os
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold, GridSearchCV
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

N_JOBS_SEARCH = -1

INPUT_TRAIN = Path("output/data_train.csv")
INPUT_TEST = Path("output/data_test.csv")
OUT = Path("output/pemodelan")
DETAIL = OUT / "detail"

TARGET = "harga"
GROUP = "property_id"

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


def tabel_prediksi(ids, aktual, prediksi, fold=None):
    aktual = np.asarray(aktual, dtype=float)
    prediksi = np.asarray(prediksi, dtype=float)

    hasil = pd.DataFrame({
        "property_id": np.asarray(ids),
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
    train = pd.read_csv(INPUT_TRAIN, dtype={GROUP: "string"})
    test = pd.read_csv(INPUT_TEST, dtype={GROUP: "string"})

    wajib = {TARGET, GROUP}

    for label, data in [("Training", train), ("Testing", test)]:
        hilang = wajib - set(data.columns)

        if hilang:
            raise ValueError(
                f"{label}: kolom wajib belum tersedia: {sorted(hilang)}. "
                "Jalankan ulang mapping, merge, preprocessing, dan data split."
            )

        if data.empty:
            raise ValueError(f"Data {label} kosong.")

        ids = data[GROUP].str.strip()

        if ids.isna().any() or ids.eq("").any():
            raise ValueError(f"{label}: property_id tidak boleh kosong.")

        data[GROUP] = ids
        data[TARGET] = pd.to_numeric(data[TARGET], errors="raise")
        target = data[TARGET].to_numpy(dtype=float)

        if not np.isfinite(target).all() or (target <= 0).any():
            raise ValueError(
                f"{label}: harga harus positif, tidak kosong, dan finite."
            )

    features = [kol for kol in train.columns if kol not in [TARGET, GROUP]]

    fitur_test = [kol for kol in test.columns if kol not in [TARGET, GROUP]]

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

    irisan = set(train[GROUP]) & set(test[GROUP])

    if irisan:
        raise ValueError(
            f"Ada {len(irisan)} property_id yang muncul di training "
            "dan testing. Perbaiki pembagian data terlebih dahulu."
        )

    if train[GROUP].nunique() < FOLDS:
        raise ValueError(
            f"Jumlah property_id unik pada training harus minimal {FOLDS}."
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

    # GridSearchCV akan mencoba SEMUA kombinasi (exhaustive search).
    # Ruang parameter diatur untuk menekan overfitting:
    # - max_samples < 1.0 & max_features < 1.0 mengurangi korelasi antar-pohon
    # - max_depth & min_samples_leaf membatasi kedalaman pohon
    param_grid = {
        "n_estimators": [300, 500],
        "max_depth": [16, 20],
        "min_samples_leaf": [2, 4],
        "max_features": [0.4, 0.6],
        "max_samples": [0.75, 0.85],
    }

    return estimator, param_grid


def konfigurasi_baseline():
    return RandomForestRegressor(random_state=SEED, n_jobs=1)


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
    groups = train[GROUP].copy()

    Xt = test[features].copy()
    yt = test[TARGET].copy()

    judul(f"DATA DAN FITUR — {NAMA_MODEL}")

    print(f"Training : {len(train):,} baris")
    print(f"Testing  : {len(test):,} baris")
    print(f"Fitur    : {len(features)}")
    print(f"Kategori : {categorical}")
    print(f"Numerik  : {numeric}")
    print(f"Metode   : GridSearchCV (exhaustive)")
    print(f"Evaluasi : {FOLDS} outer fold")
    print("Target   : harga langsung dalam Rupiah (tanpa log1p untuk menghindari bias Jensen pada RF)")

    numeric_fe = numeric + FITUR_TURUNAN

    preprocessor_dasar = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median", add_indicator=True),
                numeric,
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

    outer_splits = list(GroupKFold(n_splits=FOLDS).split(X, y, groups))

    inner_splits_per_fold = []

    for fold, (idx_train, _) in enumerate(outer_splits, start=1):
        groups_inner = groups.iloc[idx_train]

        if groups_inner.nunique() < FOLDS:
            raise ValueError(
                f"Outer fold {fold}: jumlah grup training tidak cukup "
                f"untuk {FOLDS} inner fold."
            )

        inner_splits = list(
            GroupKFold(n_splits=FOLDS).split(
                X.iloc[idx_train], y.iloc[idx_train], groups_inner,
            )
        )
        inner_splits_per_fold.append(inner_splits)

    fold_assignment = np.zeros(len(train), dtype=int)

    for fold, (_, idx_valid) in enumerate(outer_splits, start=1):
        fold_assignment[idx_valid] = fold

    if SIMPAN_DETAIL:
        pd.DataFrame({
            "property_id": groups.to_numpy(),
            "harga": y.to_numpy(),
            "outer_fold": fold_assignment,
        }).to_csv(DETAIL / "pembagian_outer_fold_rf.csv", index=False)

    estimator, param_grid = konfigurasi_model()

    pipeline = Pipeline([
        ("fe", FeatureEngineer()),
        ("pre", clone(preprocessor)),
        ("model", estimator),
    ])

    parameter_space = {
        f"model__{key}": values
        for key, values in param_grid.items()
    }

    total_kombinasi = 1
    for v in param_grid.values():
        total_kombinasi *= len(v)
    print(f"Total kombinasi GridSearchCV: {total_kombinasi}")

    # -------------------------------------------------------------------
    # A. NESTED CROSS-VALIDATION
    # -------------------------------------------------------------------

    judul(f"NESTED CV — {NAMA_MODEL}")

    fold_rows = []
    oof_predictions = np.full(len(X), np.nan)

    for fold, (idx_train, idx_valid) in enumerate(outer_splits, start=1):
        print(
            f"\n{NAMA_MODEL} | outer fold {fold}/{FOLDS}: "
            f"GridSearchCV ({total_kombinasi} kombinasi)...",
            flush=True,
        )

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=parameter_space,
            scoring="r2",
            cv=inner_splits_per_fold[fold - 1],
            refit=True,
            n_jobs=N_JOBS_SEARCH,
            error_score="raise",
            return_train_score=True,
        )

        search.fit(X.iloc[idx_train], y.iloc[idx_train])

        pred_train = search.predict(X.iloc[idx_train])
        pred_valid = search.predict(X.iloc[idx_valid])

        oof_predictions[idx_valid] = pred_valid

        metrics_train = hitung_metrik(y.iloc[idx_train], pred_train)
        metrics_valid = hitung_metrik(y.iloc[idx_valid], pred_valid)

        row = {
            "fold": fold,
            "jumlah_training": len(idx_train),
            "jumlah_validasi": len(idx_valid),
            "R2_training": metrics_train["R2"],
            **metrics_valid,
            "gap_R2": metrics_train["R2"] - metrics_valid["R2"],
        }

        fold_rows.append(row)

        print(
            f"{NAMA_MODEL} | fold {fold} | "
            f"R² train: {row['R2_training']:.4f} | "
            f"R² validasi: {row['R2']:.4f} | "
            f"RMSE: Rp {row['RMSE']:,.0f}",
            flush=True,
        )

        if SIMPAN_DETAIL:
            tabel_prediksi(
                groups.iloc[idx_valid], y.iloc[idx_valid],
                pred_valid, fold=fold,
            ).sort_values(
                "error_kuadrat", ascending=False,
            ).to_csv(
                DETAIL / f"{NAMA_MODEL}_fold_{fold}_prediksi.csv",
                index=False,
            )

    folds = pd.DataFrame(fold_rows)

    if SIMPAN_DETAIL:
        folds.to_csv(DETAIL / f"{NAMA_MODEL}_nested_cv.csv", index=False)

    oof_metrics = hitung_metrik(y, oof_predictions)

    if SIMPAN_DETAIL:
        tabel_prediksi(
            groups, y, oof_predictions, fold=fold_assignment,
        ).to_csv(
            DETAIL / f"{NAMA_MODEL}_oof_prediksi.csv", index=False,
        )

    cv_summary = {
        "Model": NAMA_MODEL,
        "R2_CV": folds["R2"].mean(),
        "R2_std": folds["R2"].std(),
        "R2_min": folds["R2"].min(),
        "R2_max": folds["R2"].max(),
        "R2_OOF": oof_metrics["R2"],
        "RMSE_OOF": oof_metrics["RMSE"],
    }

    # -------------------------------------------------------------------
    # B. TUNING FINAL PADA SELURUH DATA TRAINING
    # -------------------------------------------------------------------

    judul(f"TUNING FINAL — {NAMA_MODEL}")

    print("GridSearchCV pada seluruh data training...", flush=True)

    final_search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_space,
        scoring="r2",
        cv=outer_splits,
        refit=True,
        n_jobs=N_JOBS_SEARCH,
        error_score="raise",
        return_train_score=True,
    )

    final_search.fit(X, y)

    model = final_search.best_estimator_

    print("\nParameter terbaik:")

    for key, value in final_search.best_params_.items():
        nama_parameter = key.replace("model__", "")
        print(f"  {nama_parameter:<20}: {value}")

    print(
        f"R² CV terbaik untuk pemilihan parameter final: "
        f"{final_search.best_score_:.4f}"
    )

    if SIMPAN_DETAIL:
        pd.DataFrame(final_search.cv_results_).to_csv(
            DETAIL / f"{NAMA_MODEL}_tuning.csv", index=False,
        )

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
        "parameter_terbaik": final_search.best_params_,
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
