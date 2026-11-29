import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-key-ubah-di-env")

    MYSQL_HOST = os.environ.get("MYSQL_HOST", "127.0.0.1")
    MYSQL_PORT = int(os.environ.get("MYSQL_PORT", "3306"))
    MYSQL_USER = os.environ.get("MYSQL_USER", "root")
    MYSQL_PASSWORD = os.environ.get("MYSQL_PASSWORD", "")
    MYSQL_DATABASE = os.environ.get("MYSQL_DATABASE", "prediksi_harga_rumah")

    MODEL_DIR = Path(os.environ.get("MODEL_DIR", str(BASE_DIR.parent / "Output" / "pemodelan"))).resolve()
    DATA_TRAIN_PATH = Path(os.environ.get("DATA_TRAIN_PATH", str(BASE_DIR.parent / "Output" / "data_train.csv"))).resolve()
    DATA_TEST_PATH = Path(os.environ.get("DATA_TEST_PATH", str(BASE_DIR.parent / "Output" / "data_test.csv"))).resolve()
    EKSTERNAL_CSV_PATH = Path(os.environ.get("EKSTERNAL_CSV_PATH", str(BASE_DIR.parent / "dataset_eksternal.csv"))).resolve()
    PREPROCESSED_CSV_PATH = Path(
        os.environ.get("PREPROCESSED_CSV_PATH", str(BASE_DIR.parent / "Output" / "preprocessing" / "hasil-preprocessed.csv"))
    ).resolve()

    REFERENCE_MODEL = os.environ.get("REFERENCE_MODEL", "lightgbm")

    # Upload directories
    PUBLIC_UPLOAD_DIR = BASE_DIR / "static" / "uploads" / "iklan"
    PRIVATE_DOCS_DIR = BASE_DIR / "instance" / "private_docs"
    CANDIDATE_MODEL_DIR = BASE_DIR / "instance" / "candidate_models"

    MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB
    ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
    ALLOWED_DOC_EXTENSIONS = {"png", "jpg", "jpeg", "pdf"}

    # Aturan ambang selisih harga (persen) untuk penanda antrean verifikasi
    THRESHOLD_SELISIH_PERSEN = 50.0
