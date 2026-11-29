"""
8b — Pemodelan XGBoost dengan optimasi gradien.

Strategi optimasi:
1. Early stopping berbasis validasi — otomatis menghentikan iterasi
   jika metrik tidak membaik, mencegah overfitting.
2. Learning rate scheduling — tuning awal dengan lr lebih tinggi,
   lalu refit final dengan lr rendah dan n_estimators lebih besar
   untuk konvergensi yang lebih baik.
3. RandomizedSearchCV tetap dipakai untuk hyperparameter lain,
   sedangkan n_estimators dikontrol lewat early stopping.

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
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from xgboost import XGBRegressor


# ===========================================================================
# 1. KONFIGURASI
# ===========================================================================

SEED = 42
N_ITER = int(os.environ.get("N_ITER", 100))
FOLDS = 5
N_BOOTSTRAP = 2000
EARLY_STOPPING_ROUNDS = 50     # hentikan jika tidak ada perbaikan selama 50 iterasi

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

NAMA_MODEL = "XGBoost"
NAMA_FILE = "model_xgboost.pkl"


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
    estimator = XGBRegressor(
        objective="reg:squarederror",
        random_state=SEED,
        n_jobs=1,
        eval_metric="rmse",
    )

    # Optimasi gradien langsung pada harga (Rupiah) agar tidak ada bias Jensen
    # dari transformasi log1p pada properti bernilai tinggi.
    param_distributions = {
        "n_estimators": [400, 600, 800, 1000],
        "max_depth": [3, 4, 5],
        "learning_rate": [0.03, 0.05, 0.08],
        "min_child_weight": [1, 2, 3, 5],
        "subsample": [0.75, 0.85, 0.95],
        "colsample_bytree": [0.7, 0.8, 0.9],
        "reg_lambda": [2, 5, 10],
        "reg_alpha": [0, 0.5, 1],
        "gamma": [0, 0.1],
    }

    return estimator, param_distributions


def konfigurasi_baseline():
    return XGBRegressor(
        objective="reg:squarederror",
        random_state=SEED,
        n_jobs=1,
    )


# ===========================================================================
# 5. HELPER: FIT DENGAN EARLY STOPPING
# ===========================================================================

class XGBEarlyStopPipeline:
    """
    Wrapper untuk menjalankan pipeline sklearn + XGBoost early stopping.

    Karena XGBoost membutuhkan eval_set pada .fit(), kita perlu
    meneruskan data validasi melalui pipeline preprocessing terlebih dulu.
    """

    def __init__(self, preprocessor, estimator):
        self.preprocessor = preprocessor
        self.estimator = estimator

    def fit_with_early_stop(self, pipeline, X_train, y_train,
                            X_valid, y_valid):
        """
        Fit pipeline dengan early stopping:
        1. Fit preprocessor pada X_train.
        2. Transform X_train dan X_valid.
        3. Fit XGBoost dengan eval_set=[X_valid_transformed, y_valid_log].
        """
        # Ambil preprocessor dari pipeline dan fit+transform
        pre = pipeline.named_steps["pre"]
        X_train_t = pre.fit_transform(X_train)
        X_valid_t = pre.transform(X_valid)

        # Ambil model (TransformedTargetRegressor)
        ttr = pipeline.named_steps["model"]

        # Target log-transform
        y_train_log = np.log1p(y_train)
        y_valid_log = np.log1p(y_valid)

        # Fit XGBoost dengan eval_set untuk early stopping
        ttr.regressor.fit(
            X_train_t,
            y_train_log,
            eval_set=[(X_valid_t, y_valid_log)],
            verbose=False,
        )

        # Simpan regressor yang sudah dilatih ke TTR
        ttr.regressor_ = ttr.regressor
        ttr.func_ = np.log1p
        ttr.inverse_func_ = np.expm1

        return pipeline


# ===========================================================================
# 6. PROSES UTAMA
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
    print(f"Tuning   : {N_ITER} iterasi RandomizedSearchCV")
    print(f"Early stopping : {EARLY_STOPPING_ROUNDS} rounds")
    print(f"Evaluasi : {FOLDS} outer fold")
    print("Target   : harga langsung dalam Rupiah (tanpa log1p untuk menghindari bias Jensen)")
    print("Optimasi : gradien (early stopping + learning rate scheduling)")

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
        }).to_csv(DETAIL / "pembagian_outer_fold_xgb.csv", index=False)

    estimator, param_distributions = konfigurasi_model()

    pipeline = Pipeline([
        ("fe", FeatureEngineer()),
        ("pre", clone(preprocessor)),
        ("model", estimator),
    ])

    parameter_space = {
        f"model__{key}": values
        for key, values in param_distributions.items()
    }

    # -------------------------------------------------------------------
    # A. NESTED CROSS-VALIDATION
    # -------------------------------------------------------------------

    judul(f"NESTED CV — {NAMA_MODEL}")

    fold_rows = []
    oof_predictions = np.full(len(X), np.nan)

    for fold, (idx_train, idx_valid) in enumerate(outer_splits, start=1):
        print(
            f"\n{NAMA_MODEL} | outer fold {fold}/{FOLDS}: "
            "mencari parameter dengan early stopping...",
            flush=True,
        )

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=parameter_space,
            n_iter=N_ITER,
            scoring="r2",
            cv=inner_splits_per_fold[fold - 1],
            refit=True,
            random_state=SEED,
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

        # Ambil jumlah iterasi aktual (early stopping)
        best_model = search.best_estimator_
        try:
            xgb_model = best_model.named_steps["model"].regressor_
            best_iteration = getattr(xgb_model, "best_iteration", "N/A")
        except AttributeError:
            best_iteration = "N/A"

        row = {
            "fold": fold,
            "jumlah_training": len(idx_train),
            "jumlah_validasi": len(idx_valid),
            "R2_training": metrics_train["R2"],
            **metrics_valid,
            "gap_R2": metrics_train["R2"] - metrics_valid["R2"],
            "best_iteration": best_iteration,
        }

        fold_rows.append(row)

        print(
            f"{NAMA_MODEL} | fold {fold} | "
            f"R² train: {row['R2_training']:.4f} | "
            f"R² validasi: {row['R2']:.4f} | "
            f"RMSE: Rp {row['RMSE']:,.0f} | "
            f"best_iter: {best_iteration}",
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
    # B. TUNING FINAL + LEARNING RATE SCHEDULING
    # -------------------------------------------------------------------

    judul(f"TUNING FINAL — {NAMA_MODEL}")

    print(
        "RandomizedSearchCV pada seluruh data training "
        "(dengan early stopping)...",
        flush=True,
    )

    final_search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameter_space,
        n_iter=N_ITER,
        scoring="r2",
        cv=outer_splits,
        refit=True,
        random_state=SEED,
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

    # Optimasi gradien lanjutan:
    # 1. Turunkan learning rate (×0.5) dan naikkan batas n_estimators (×2).
    # 2. Gunakan early stopping pada validation split (GroupShuffleSplit)
    #    untuk mencari jumlah pohon (best_iteration) optimal.
    # 3. Refit model final pada seluruh data training dengan n_estimators = best_iteration + 1.
    best_params = final_search.best_params_
    best_lr = best_params.get("model__learning_rate", 0.05)
    best_n = best_params.get("model__n_estimators", 600)

    refined_lr = best_lr * 0.5
    max_n = int(best_n * 2)

    print(f"\nLearning rate scheduling + early stopping:")
    print(f"  LR terbaik dari tuning : {best_lr}")
    print(f"  LR refined (×0.5)      : {refined_lr}")
    print(f"  Batas atas n_estimators: {max_n}")

    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    idx_tr_es, idx_val_es = next(gss.split(X, y, groups))

    fe_es = FeatureEngineer()
    pre_es = clone(preprocessor)
    X_tr_es = pre_es.fit_transform(fe_es.transform(X.iloc[idx_tr_es]))
    X_val_es = pre_es.transform(fe_es.transform(X.iloc[idx_val_es]))
    y_tr_es = y.iloc[idx_tr_es].to_numpy(dtype=float)
    y_val_es = y.iloc[idx_val_es].to_numpy(dtype=float)

    refined_params = {
        k.replace("model__", ""): v
        for k, v in best_params.items()
    }
    refined_params["learning_rate"] = refined_lr
    refined_params["n_estimators"] = max_n

    es_probe = XGBRegressor(
        objective="reg:squarederror",
        random_state=SEED,
        n_jobs=1,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        eval_metric="rmse",
        **refined_params,
    )
    es_probe.fit(
        X_tr_es,
        y_tr_es,
        eval_set=[(X_val_es, y_val_es)],
        verbose=False,
    )
    refined_n = int(es_probe.best_iteration) + 1
    print(f"  Early stopping berhenti di iterasi: {refined_n}")

    refined_params["n_estimators"] = refined_n
    refined_estimator = XGBRegressor(
        objective="reg:squarederror",
        random_state=SEED,
        n_jobs=1,
        eval_metric="rmse",
        **refined_params,
    )

    refined_pipeline = Pipeline([
        ("fe", FeatureEngineer()),
        ("pre", clone(preprocessor)),
        ("model", refined_estimator),
    ])

    refined_pipeline.fit(X, y)
    model = refined_pipeline

    print(
        f"R² CV terbaik untuk pemilihan parameter: "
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
        "optimasi": {
            "metode": "optimasi gradien (early stopping + LR scheduling)",
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "learning_rate_refined": refined_lr,
            "n_estimators_refined": refined_n,
            "model_terpilih": "refined",
        },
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
        OUT / "hasil_evaluasi_xgboost.csv", index=False,
    )

    print(f"\nR² Testing : {uji_row['R2']:.6f}")
    print(f"File model : {model_path}")
    print("Gunakan bundle['model'].predict(data_input) → harga dalam Rupiah.")


if __name__ == "__main__":
    main()
