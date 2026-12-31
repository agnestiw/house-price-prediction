import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _resolve_cfg_path(env_key: str, default_rel: Path) -> Path:
    raw = os.environ.get(env_key)
    if not raw:
        cand = BASE_DIR.parent / default_rel
    else:
        p = Path(raw)
        cand = p if p.is_absolute() else (BASE_DIR / p)
    if not cand.exists():
        # Fallback lintas OS (case-sensitive Linux/Colab vs macOS/Windows: Output vs output)
        parts = list(cand.parts)
        for idx, part in enumerate(parts):
            if part in ("Output", "output"):
                alt_parts = list(parts)
                alt_parts[idx] = "output" if part == "Output" else "Output"
                alt = Path(*alt_parts)
                if alt.exists():
                    return alt.resolve()
    return cand.resolve()


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-key-ubah-di-env")

    MYSQL_HOST = os.environ.get("MYSQL_HOST", "127.0.0.1")
    MYSQL_PORT = int(os.environ.get("MYSQL_PORT", "3306"))
    MYSQL_USER = os.environ.get("MYSQL_USER", "root")
    MYSQL_PASSWORD = os.environ.get("MYSQL_PASSWORD", "")
    MYSQL_DATABASE = os.environ.get("MYSQL_DATABASE", "prediksi_harga_rumah")

    MODEL_DIR = _resolve_cfg_path("MODEL_DIR", Path("output") / "pemodelan")
    DATA_TRAIN_PATH = _resolve_cfg_path("DATA_TRAIN_PATH", Path("output") / "data_train.csv")
    DATA_TEST_PATH = _resolve_cfg_path("DATA_TEST_PATH", Path("output") / "data_test.csv")
    EKSTERNAL_CSV_PATH = _resolve_cfg_path("EKSTERNAL_CSV_PATH", Path("dataset_eksternal.csv"))
    PREPROCESSED_CSV_PATH = _resolve_cfg_path(
        "PREPROCESSED_CSV_PATH", Path("output") / "preprocessing" / "hasil-preprocessed.csv"
    )

    REFERENCE_MODEL = os.environ.get("REFERENCE_MODEL", "average")

    # Upload directories
    PUBLIC_UPLOAD_DIR = BASE_DIR / "static" / "uploads" / "iklan"
    PRIVATE_DOCS_DIR = BASE_DIR / "instance" / "private_docs"
    CANDIDATE_MODEL_DIR = BASE_DIR / "instance" / "candidate_models"

    MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB
    ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
    ALLOWED_DOC_EXTENSIONS = {"png", "jpg", "jpeg", "pdf"}

    # Aturan ambang selisih harga (persen) untuk penanda antrean verifikasi
    THRESHOLD_SELISIH_PERSEN = 50.0
