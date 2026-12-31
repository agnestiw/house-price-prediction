"""
Layanan inferensi bersama untuk model prediksi harga rumah Kota Surabaya
(Random Forest, XGBoost, dan LightGBM).

Kontrak fitur & encoding diselaraskan 100% dengan 4_preprocessing.py dan
artefak final di Output/pemodelan/model_*.pkl:
- 16 fitur input:
  ['kecamatan', 'KPR', 'luas tanah', 'luas bangunan', 'kamar tidur',
   'kamar mandi', 'sertifikat', 'daya listrik', 'jumlah lantai',
   'lebar jalan', 'Tahun', 'Wilayah', 'Jumlah Penduduk', 'UMK',
   'Inflasi y-o-y', 'Nilai Tanah Zona']
- Pipeline di dalam .pkl sudah memuat FeatureEngineer, SimpleImputer,
  OneHotEncoder, dan (untuk LightGBM) TransformedTargetRegressor(log1p/expm1),
  sehingga predict() langsung mengembalikan harga dalam satuan Rupiah.
"""
import pickle
import re
import shutil
import threading
from datetime import datetime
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor


# ===========================================================================
# 1. KAMUS ENCODING & KONSTANTA (IDENTIK DENGAN 4_preprocessing.py)
# ===========================================================================

KECAMATAN_SURABAYA = sorted([
    "Asemrowo", "Benowo", "Bubutan", "Bulak", "Dukuh Pakis",
    "Gayungan", "Genteng", "Gubeng", "Gunung Anyar", "Jambangan",
    "Karang Pilang", "Kenjeran", "Krembangan", "Lakarsantri", "Mulyorejo",
    "Pabean Cantian", "Pakal", "Rungkut", "Sambikerep", "Sawahan",
    "Semampir", "Simokerto", "Sukolilo", "Sukomanunggal", "Tambaksari",
    "Tandes", "Tegalsari", "Tenggilis Mejoyo", "Wiyung", "Wonocolo",
    "Wonokromo",
])

WILAYAH_SURABAYA = sorted([
    "Surabaya Barat", "Surabaya Pusat", "Surabaya Selatan",
    "Surabaya Timur", "Surabaya Utara",
])

WILAYAH_ALIAS = {
    "barat": "Surabaya Barat",
    "pusat": "Surabaya Pusat",
    "selatan": "Surabaya Selatan",
    "timur": "Surabaya Timur",
    "utara": "Surabaya Utara",
    "surabaya barat": "Surabaya Barat",
    "surabaya pusat": "Surabaya Pusat",
    "surabaya selatan": "Surabaya Selatan",
    "surabaya timur": "Surabaya Timur",
    "surabaya utara": "Surabaya Utara",
}

ENCODING = {
    "sertifikat": {"Lainnya": 0, "SHM": 1, "HGB": 2, "SHP": 3, "Girik": 4},
    "KPR": {"Tidak Diketahui": 0, "Tidak": 1, "Bisa": 2},
    "kecamatan": {k: i for i, k in enumerate(KECAMATAN_SURABAYA)},
    "Wilayah": {w: i for i, w in enumerate(WILAYAH_SURABAYA)},
}

SERTIFIKAT_CHOICES = ["SHM", "HGB", "SHP", "Girik", "Lainnya"]
KPR_CHOICES = ["Bisa", "Tidak", "Tidak Diketahui"]
LEBAR_JALAN_CHOICES = [
    "1 Mobil",
    "2 Mobil",
    "3 Mobil",
    "4 Mobil atau lebih",
    "Tidak Diketahui",
]

FEATURE_ORDER = [
    "kecamatan",
    "KPR",
    "luas tanah",
    "luas bangunan",
    "kamar tidur",
    "kamar mandi",
    "sertifikat",
    "daya listrik",
    "jumlah lantai",
    "lebar jalan",
    "Tahun",
    "Wilayah",
    "Jumlah Penduduk",
    "UMK",
    "Inflasi y-o-y",
    "Nilai Tanah Zona",
]

MODEL_FILES = {
    "random_forest": ("Random Forest", "model_random_forest.pkl", "hasil_evaluasi_random_forest.csv"),
    "xgboost": ("XGBoost", "model_xgboost.pkl", "hasil_evaluasi_xgboost.csv"),
    "lightgbm": ("LightGBM", "model_lightgbm.pkl", "hasil_evaluasi_lightgbm.csv"),
}


# ===========================================================================
# 2. FEATURE ENGINEER (DIPERLUKAN SAAT UNPICKLE .PKL)
# ===========================================================================

class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Menambahkan fitur turunan domain properti secara deterministik."""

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

        total_kamar = kt + km

        X["rasio_lb_lt"] = np.where(lt > 0, lb / lt, np.nan)
        X["luas_total"] = lt + lb
        X["estimasi_nilai_tanah"] = lt * ntz
        X["total_kamar"] = total_kamar
        X["luas_per_lantai"] = np.where(jl > 0, lb / jl, lb)
        X["rasio_kamar_luas"] = np.where(lb > 0, total_kamar / lb, np.nan)
        X["ntz_x_lb"] = ntz * lb
        return X


def _ensure_main_feature_engineer():
    """Pastikan __main__.FeatureEngineer memakai superset fitur turunan agar kompatibel semua .pkl."""
    import __main__
    setattr(__main__, "FeatureEngineer", FeatureEngineer)


def load_bundle(path: Path):
    _ensure_main_feature_engineer()
    try:
        return joblib.load(path)
    except AttributeError:
        # Fallback unpickler jika __main__ berbeda (mis. gunicorn)
        class _CustomUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if name == "FeatureEngineer":
                    return FeatureEngineer
                return super().find_class(module, name)

        with open(path, "rb") as f:
            return _CustomUnpickler(f).load()


# ===========================================================================
# 3. FUNGSI ENCODING INPUT
# ===========================================================================

KECAMATAN_ALIAS = {
    "asem rowo": "Asemrowo",
    "asemrowo": "Asemrowo",
    "karangpilang": "Karang Pilang",
    "karang pilang": "Karang Pilang",
}

def encode_kecamatan(nama: str) -> int:
    key = re.sub(r"\s+", " ", str(nama).strip()).lower()
    canonical = KECAMATAN_ALIAS.get(key, key)
    peta = {k.lower(): v for k, v in ENCODING["kecamatan"].items()}
    if canonical.lower() not in peta:
        raise ValueError(f"Kecamatan tidak dikenal oleh model: '{nama}'.")
    return peta[canonical.lower()]


def encode_wilayah(nama: str) -> int:
    key = re.sub(r"\s+", " ", str(nama).strip()).lower()
    canonical = WILAYAH_ALIAS.get(key)
    if not canonical or canonical not in ENCODING["Wilayah"]:
        raise ValueError(f"Wilayah tidak dikenal oleh model: '{nama}'.")
    return ENCODING["Wilayah"][canonical]


def encode_sertifikat(nilai: str) -> int:
    key = str(nilai).strip().lower()
    peta = {k.lower(): v for k, v in ENCODING["sertifikat"].items()}
    return peta.get(key, ENCODING["sertifikat"]["Lainnya"])


def encode_kpr(nilai: str) -> int:
    key = str(nilai).strip().lower()
    peta = {k.lower(): v for k, v in ENCODING["KPR"].items()}
    return peta.get(key, ENCODING["KPR"]["Tidak Diketahui"])


def encode_lebar_jalan(nilai) -> int:
    m = re.search(r"\d+", str(nilai))
    if not m:
        return 0
    return min(int(m.group(0)), 4)


def build_feature_dataframe(specs: dict, kecamatan_rows: list[dict]) -> pd.DataFrame:
    """
    Menggabungkan spesifikasi rumah dengan daftar baris kecamatan + indikator ekonomi
    menjadi DataFrame dengan nama, urutan, dan tipe kolom sesuai kontrak pipeline model.
    """
    sertifikat_code = encode_sertifikat(specs["legalitas"])
    kpr_code = encode_kpr(specs["kpr"])
    lebar_code = encode_lebar_jalan(specs["lebar_jalan_depan"])
    daya = specs.get("daya_listrik")
    daya_val = float(daya) if daya not in (None, "", np.nan) else np.nan

    records = []
    for row in kecamatan_rows:
        records.append({
            "kecamatan": encode_kecamatan(row["nama_kecamatan"]),
            "KPR": kpr_code,
            "luas tanah": float(specs["luas_tanah"]),
            "luas bangunan": float(specs["luas_bangunan"]),
            "kamar tidur": float(specs["jumlah_kamar_tidur"]),
            "kamar mandi": float(specs["jumlah_kamar_mandi"]),
            "sertifikat": sertifikat_code,
            "daya listrik": daya_val,
            "jumlah lantai": float(specs["jumlah_lantai"]),
            "lebar jalan": lebar_code,
            "Tahun": int(row["tahun"]),
            "Wilayah": encode_wilayah(row["wilayah"]),
            "Jumlah Penduduk": float(row["jumlah_penduduk"]),
            "UMK": float(row["umk"]),
            "Inflasi y-o-y": float(row["inflasi"]),
            "Nilai Tanah Zona": float(row["nilai_tanah_zona"]),
        })

    df = pd.DataFrame(records, columns=FEATURE_ORDER)
    return df


# ===========================================================================
# 4. MODEL REGISTRY (SINGLETON PER PROSES + THREAD-SAFE RELOAD)
# ===========================================================================

class ModelRegistry:
    def __init__(self):
        self._lock = threading.RLock()
        self._bundles = {}
        self._errors = {}
        self._eval_metrics = {}
        self._model_dir: Path | None = None

    def init_app(self, app):
        self._model_dir = Path(app.config["MODEL_DIR"])
        self.load_all()

    def load_all(self, custom_paths: dict[str, Path] | None = None):
        with self._lock:
            self._bundles.clear()
            self._errors.clear()
            self._eval_metrics.clear()

            if self._model_dir is None:
                return

            for key, (label, filename, eval_csv) in MODEL_FILES.items():
                path = custom_paths[key] if (custom_paths and key in custom_paths) else (self._model_dir / filename)
                if not path.exists():
                    self._errors[key] = f"File model tidak ditemukan: {path}"
                else:
                    try:
                        bundle = load_bundle(path)
                        self._bundles[key] = bundle
                    except Exception as exc:
                        self._errors[key] = f"Gagal memuat {path.name}: {exc}"

                eval_path = self._model_dir / eval_csv
                if eval_path.exists():
                    try:
                        df_eval = pd.read_csv(eval_path)
                        if not df_eval.empty:
                            row = df_eval.iloc[0].to_dict()
                            self._eval_metrics[key] = row
                    except Exception:
                        pass

    def status(self):
        with self._lock:
            return {
                "ready": len(self._bundles) == len(MODEL_FILES),
                "loaded": list(self._bundles.keys()),
                "errors": dict(self._errors),
                "eval_metrics": dict(self._eval_metrics),
                "model_dir": str(self._model_dir) if self._model_dir else "",
            }

    def get_eval_metrics(self):
        with self._lock:
            return dict(self._eval_metrics)

    def predict_all_kecamatan(self, specs: dict, kecamatan_rows: list[dict]) -> dict:
        with self._lock:
            if len(self._bundles) < len(MODEL_FILES):
                missing_msg = "; ".join(f"{k}: {v}" for k, v in self._errors.items())
                raise RuntimeError(
                    f"Model prediksi belum lengkap/tersedia. {missing_msg}"
                )

            X = build_feature_dataframe(specs, kecamatan_rows)
            preds = {}
            for key in ("random_forest", "xgboost", "lightgbm"):
                model = self._bundles[key]["model"]
                y_hat = np.asarray(model.predict(X), dtype=float)
                if not np.isfinite(y_hat).all():
                    raise ValueError(f"Output prediksi {key} mengandung nilai tidak valid.")
                preds[key] = y_hat

        rows_out = []
        all_values = []
        for idx, kec in enumerate(kecamatan_rows):
            rf_val = float(preds["random_forest"][idx])
            xgb_val = float(preds["xgboost"][idx])
            lgbm_val = float(preds["lightgbm"][idx])
            all_values.extend([rf_val, xgb_val, lgbm_val])
            rows_out.append({
                "id_kecamatan": kec["id_kecamatan"],
                "kecamatan": kec["nama_kecamatan"],
                "wilayah": kec["wilayah"],
                "random_forest": rf_val,
                "xgboost": xgb_val,
                "lightgbm": lgbm_val,
            })

        per_model = {}
        for key, label in [
            ("random_forest", "Random Forest"),
            ("xgboost", "XGBoost"),
            ("lightgbm", "LightGBM"),
        ]:
            min_row = min(rows_out, key=lambda r: r[key])
            max_row = max(rows_out, key=lambda r: r[key])
            per_model[key] = {
                "label": label,
                "min_harga": min_row[key],
                "min_kecamatan": min_row["kecamatan"],
                "max_harga": max_row[key],
                "max_kecamatan": max_row["kecamatan"],
            }

        return {
            "rows": rows_out,
            "total_kecamatan": len(rows_out),
            "total_estimasi": len(all_values),
            "overall_min": float(min(all_values)),
            "overall_max": float(max(all_values)),
            "per_model": per_model,
        }

    def predict_single_kecamatan(
        self,
        specs: dict,
        kecamatan_row: dict,
        model_key: str = "lightgbm",
    ) -> float:
        with self._lock:
            if model_key not in self._bundles:
                err = self._errors.get(model_key, "Model belum dimuat.")
                raise RuntimeError(f"Model acuan '{model_key}' belum tersedia: {err}")
            X = build_feature_dataframe(specs, [kecamatan_row])
            model = self._bundles[model_key]["model"]
            pred = float(np.asarray(model.predict(X), dtype=float)[0])
            return pred

    def predict_single_kecamatan_all(
        self,
        specs: dict,
        kecamatan_row: dict,
        reference_key: str = "average",
    ) -> dict:
        """
        Menjalankan ketiga model (Random Forest, XGBoost, LightGBM) untuk 1 kecamatan.
        Mengembalikan masing-masing estimasi, rata-rata, min, max, dan nilai acuan utama.
        """
        with self._lock:
            if len(self._bundles) < len(MODEL_FILES):
                missing_msg = "; ".join(f"{k}: {v}" for k, v in self._errors.items())
                raise RuntimeError(f"Model prediksi belum lengkap/tersedia. {missing_msg}")

            X = build_feature_dataframe(specs, [kecamatan_row])
            rf_val = float(np.asarray(self._bundles["random_forest"]["model"].predict(X), dtype=float)[0])
            xgb_val = float(np.asarray(self._bundles["xgboost"]["model"].predict(X), dtype=float)[0])
            lgbm_val = float(np.asarray(self._bundles["lightgbm"]["model"].predict(X), dtype=float)[0])

        vals = [rf_val, xgb_val, lgbm_val]
        avg_val = float(sum(vals) / len(vals))
        ref_map = {
            "random_forest": rf_val,
            "xgboost": xgb_val,
            "lightgbm": lgbm_val,
            "average": avg_val,
        }
        ref_val = ref_map.get(reference_key, avg_val)

        return {
            "random_forest": rf_val,
            "xgboost": xgb_val,
            "lightgbm": lgbm_val,
            "average": avg_val,
            "min": float(min(vals)),
            "max": float(max(vals)),
            "reference": ref_val,
            "reference_key": reference_key if reference_key in ref_map else "average",
        }

    def apply_candidate_models(self, candidate_paths: dict[str, Path], eval_results: dict[str, dict]):
        """Menyalin model kandidat ke MODEL_DIR dan memuat ulang registry secara aman."""
        with self._lock:
            if self._model_dir is None:
                raise RuntimeError("MODEL_DIR belum dikonfigurasi.")
            self._model_dir.mkdir(parents=True, exist_ok=True)
            for key, (_, filename, eval_csv) in MODEL_FILES.items():
                if key in candidate_paths and candidate_paths[key].exists():
                    shutil.copy2(candidate_paths[key], self._model_dir / filename)
                if key in eval_results:
                    pd.DataFrame([eval_results[key]]).to_csv(
                        self._model_dir / eval_csv, index=False
                    )
            self.load_all()


model_registry = ModelRegistry()


# ===========================================================================
# 5. PELATIHAN KANDIDAT MODEL BARU (HALAMAN 15 ADMIN)
# ===========================================================================

def train_candidate_models(
    data_train_path: Path,
    data_test_path: Path,
    extra_rumah_rows: list[dict],
    candidate_dir: Path,
) -> dict:
    """
    Melatih kandidat 3 model (RF, XGBoost, LightGBM) menggunakan data_train.csv
    ditambah data rumah baru dari MySQL. data_test.csv tetap dipisah murni untuk evaluasi.
    Mengembalikan dict hasil evaluasi kandidat dan path file kandidat.
    """
    if not data_train_path.exists():
        raise FileNotFoundError(f"Dataset training tidak ditemukan: {data_train_path}")
    if not data_test_path.exists():
        raise FileNotFoundError(f"Dataset testing tidak ditemukan: {data_test_path}")

    train_df = pd.read_csv(data_train_path, encoding="utf-8-sig")
    test_df = pd.read_csv(data_test_path, encoding="utf-8-sig")

    # Abaikan kolom lama seperti property_id jika masih ada di file lama; pastikan 16 fitur + harga tersedia
    wajib_kolom = set(FEATURE_ORDER) | {"harga"}
    for label_ds, df_cek in [("data_train.csv", train_df), ("data_test.csv", test_df)]:
        kurang = wajib_kolom - set(df_cek.columns)
        if kurang:
            raise ValueError(f"{label_ds} kekurangan kolom wajib: {sorted(kurang)}")

    if extra_rumah_rows:
        extra_records = []
        for r in extra_rumah_rows:
            extra_records.append({
                "harga": float(r["harga_rumah"]),
                "kecamatan": encode_kecamatan(r["nama_kecamatan"]),
                "KPR": encode_kpr(r["kpr"]),
                "luas tanah": float(r["luas_tanah"]),
                "luas bangunan": float(r["luas_bangunan"]),
                "kamar tidur": float(r["jumlah_kamar_tidur"]),
                "kamar mandi": float(r["jumlah_kamar_mandi"]),
                "sertifikat": encode_sertifikat(r["legalitas"]),
                "daya listrik": float(r["daya_listrik"]) if r.get("daya_listrik") not in (None, "") else np.nan,
                "jumlah lantai": float(r["jumlah_lantai"]),
                "lebar jalan": encode_lebar_jalan(r["lebar_jalan_depan"]),
                "Tahun": int(r["tahun"]),
                "Wilayah": encode_wilayah(r["wilayah"]),
                "Jumlah Penduduk": float(r["jumlah_penduduk"]),
                "UMK": float(r["umk"]),
                "Inflasi y-o-y": float(r["inflasi"]),
                "Nilai Tanah Zona": float(r["nilai_tanah_zona"]),
            })
        extra_df = pd.DataFrame(extra_records)
        train_df = pd.concat([train_df, extra_df], ignore_index=True)

    X_train = train_df[FEATURE_ORDER].copy()
    y_train = pd.to_numeric(train_df["harga"], errors="raise").to_numpy(dtype=float)

    X_test = test_df[FEATURE_ORDER].copy()
    y_test = pd.to_numeric(test_df["harga"], errors="raise").to_numpy(dtype=float)

    categorical = ["kecamatan", "Wilayah", "sertifikat", "KPR", "lebar jalan"]
    numeric = [c for c in FEATURE_ORDER if c not in categorical]
    numeric_fe_5 = numeric + [
        "rasio_lb_lt", "luas_total", "estimasi_nilai_tanah",
        "total_kamar", "luas_per_lantai",
    ]
    numeric_fe_7 = numeric_fe_5 + ["rasio_kamar_luas", "ntz_x_lb"]

    def _make_preprocessor(num_cols):
        return ColumnTransformer(
            transformers=[
                ("num", SimpleImputer(strategy="median", add_indicator=True), num_cols),
                ("cat", Pipeline([
                    ("fill", SimpleImputer(strategy="most_frequent")),
                    ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]), categorical),
            ],
            remainder="drop",
        )

    candidate_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    configs = {
        "random_forest": (
            "Random Forest",
            RandomForestRegressor(
                n_estimators=300, max_depth=20, min_samples_leaf=2,
                max_features=0.35, bootstrap=False, random_state=42, n_jobs=-1,
            ),
            False,
            numeric_fe_5,
        ),
        "xgboost": (
            "XGBoost",
            XGBRegressor(
                objective="reg:squarederror", n_estimators=400, max_depth=6,
                min_child_weight=1, gamma=0, learning_rate=0.03,
                subsample=0.95, colsample_bytree=0.5, reg_alpha=1,
                reg_lambda=10, random_state=42, n_jobs=-1,
            ),
            False,
            numeric_fe_5,
        ),
        "lightgbm": (
            "LightGBM",
            LGBMRegressor(
                n_estimators=500, num_leaves=50, max_depth=5,
                min_child_samples=5, learning_rate=0.08, subsample=0.9,
                subsample_freq=1, colsample_bytree=0.6, reg_lambda=0,
                reg_alpha=0.5, random_state=42, n_jobs=-1, verbosity=-1,
            ),
            True,
            numeric_fe_7,
        ),
    }

    results = {}
    candidate_paths = {}
    candidate_params = {}

    for key, (label, est, use_log, num_cols) in configs.items():
        model_step = (
            TransformedTargetRegressor(regressor=est, func=np.log1p, inverse_func=np.expm1)
            if use_log else est
        )
        pipe = Pipeline([
            ("fe", FeatureEngineer()),
            ("pre", _make_preprocessor(num_cols)),
            ("model", model_step),
        ])
        pipe.fit(X_train, y_train)
        y_pred = np.asarray(pipe.predict(X_test), dtype=float)

        metrics = {
            "Model": label,
            "Data": "Testing",
            "R2": float(r2_score(y_test, y_pred)),
            "MAE": float(mean_absolute_error(y_test, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "MAPE": float(100.0 * mean_absolute_percentage_error(y_test, y_pred)),
        }
        results[key] = metrics

        cand_path = candidate_dir / f"candidate_{key}_{ts}.pkl"
        clean_params = {
            k: v for k, v in est.get_params().items()
            if v is not None and isinstance(v, (int, float, str, bool))
        }
        candidate_params[key] = clean_params
        bundle = {
            "model": pipe,
            "nama_model": label,
            "fitur": FEATURE_ORDER,
            "fitur_kategorikal": categorical,
            "fitur_numerik": numeric,
            "parameter_terbaik": clean_params,
            "target_transform_internal": "log1p/expm1" if use_log else "none",
            "output": "harga dalam Rupiah",
            "trained_at": datetime.now().isoformat(),
            "jumlah_data": len(train_df),
        }
        joblib.dump(bundle, cand_path)
        candidate_paths[key] = cand_path

    return {
        "jumlah_data": len(train_df),
        "jumlah_test": len(test_df),
        "results": results,
        "candidate_paths": {k: str(v) for k, v in candidate_paths.items()},
        "candidate_params": candidate_params,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
