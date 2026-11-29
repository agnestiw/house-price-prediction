import re
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from werkzeug.utils import secure_filename

from ml_service import KPR_CHOICES, LEBAR_JALAN_CHOICES, SERTIFIKAT_CHOICES


# ===========================================================================
# 1. IN-MEMORY PREDICTION CACHE (CONCURRENCY-SAFE PER REQUEST TOKEN)
# ===========================================================================

class PredictionResultStore:
    """Menyimpan hasil prediksi per permintaan (UUID) agar aman untuk pengguna bersamaan."""

    def __init__(self, max_items: int = 200):
        self._lock = threading.Lock()
        self._store = OrderedDict()
        self._max_items = max_items

    def put(self, payload: dict) -> str:
        token = uuid.uuid4().hex
        with self._lock:
            self._store[token] = payload
            self._store.move_to_end(token)
            while len(self._store) > self._max_items:
                self._store.popitem(last=False)
        return token

    def get(self, token: str):
        with self._lock:
            return self._store.get(token)


prediction_store = PredictionResultStore()


# ===========================================================================
# 2. FORMATTING HELPERS
# ===========================================================================

def format_rupiah(value) -> str:
    if value is None:
        return "-"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "-"
    s = f"{v:,.0f}".replace(",", ".")
    return f"Rp {s}"


def format_singkat_rupiah(value) -> str:
    if value is None:
        return "-"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "-"
    if v >= 1e9:
        return f"Rp {v / 1e9:,.2f} Miliar".replace(",", "X").replace(".", ",").replace("X", ".")
    if v >= 1e6:
        return f"Rp {v / 1e6:,.1f} Juta".replace(",", "X").replace(".", ",").replace("X", ".")
    return format_rupiah(v)


def build_wa_link(no_hp: str, judul_iklan: str) -> str:
    digits = re.sub(r"\D+", "", str(no_hp or ""))
    if digits.startswith("0"):
        digits = "62" + digits[1:]
    elif digits.startswith("8"):
        digits = "62" + digits
    from urllib.parse import quote
    pesan = quote(f"Halo, saya tertarik dengan iklan rumah '{judul_iklan}' di Surabaya.")
    return f"https://wa.me/{digits}?text={pesan}"


# ===========================================================================
# 3. VALIDASI FORM SPESIFIKASI RUMAH
# ===========================================================================

def validate_house_specs(form_data) -> tuple[dict | None, dict[str, str]]:
    """
    Memvalidasi input spesifikasi rumah per kolom.
    Mengembalikan (specs_dict, errors_dict).
    """
    errors = {}
    specs = {}

    # legalitas / sertifikat
    legalitas = (form_data.get("legalitas") or "").strip()
    if legalitas not in SERTIFIKAT_CHOICES:
        errors["legalitas"] = "Pilih jenis legalitas/sertifikat yang valid."
    else:
        specs["legalitas"] = legalitas

    # kpr
    kpr = (form_data.get("kpr") or "").strip()
    if kpr not in KPR_CHOICES:
        errors["kpr"] = "Pilih status KPR yang valid."
    else:
        specs["kpr"] = kpr

    # lebar jalan depan
    lebar = (form_data.get("lebar_jalan_depan") or "").strip()
    if lebar not in LEBAR_JALAN_CHOICES:
        errors["lebar_jalan_depan"] = "Pilih lebar jalan depan yang valid."
    else:
        specs["lebar_jalan_depan"] = lebar

    # luas tanah
    try:
        lt = float(form_data.get("luas_tanah", ""))
        if lt < 10 or lt > 100000:
            errors["luas_tanah"] = "Luas tanah harus antara 10 hingga 100.000 m²."
        else:
            specs["luas_tanah"] = lt
    except ValueError:
        errors["luas_tanah"] = "Luas tanah harus berupa angka."

    # luas bangunan
    try:
        lb = float(form_data.get("luas_bangunan", ""))
        if lb < 15 or lb > 100000:
            errors["luas_bangunan"] = "Luas bangunan harus antara 15 hingga 100.000 m²."
        else:
            specs["luas_bangunan"] = lb
    except ValueError:
        errors["luas_bangunan"] = "Luas bangunan harus berupa angka."

    # kamar tidur
    try:
        kt = int(form_data.get("jumlah_kamar_tidur", ""))
        if kt < 1 or kt > 50:
            errors["jumlah_kamar_tidur"] = "Jumlah kamar tidur harus antara 1 hingga 50."
        else:
            specs["jumlah_kamar_tidur"] = kt
    except ValueError:
        errors["jumlah_kamar_tidur"] = "Jumlah kamar tidur harus berupa bilangan bulat."

    # kamar mandi
    try:
        km = int(form_data.get("jumlah_kamar_mandi", ""))
        if km < 1 or km > 50:
            errors["jumlah_kamar_mandi"] = "Jumlah kamar mandi harus antara 1 hingga 50."
        else:
            specs["jumlah_kamar_mandi"] = km
    except ValueError:
        errors["jumlah_kamar_mandi"] = "Jumlah kamar mandi harus berupa bilangan bulat."

    # jumlah lantai
    try:
        jl = int(form_data.get("jumlah_lantai", ""))
        if jl < 1 or jl > 10:
            errors["jumlah_lantai"] = "Jumlah lantai harus antara 1 hingga 10."
        else:
            specs["jumlah_lantai"] = jl
    except ValueError:
        errors["jumlah_lantai"] = "Jumlah lantai harus berupa bilangan bulat."

    # daya listrik (opsional atau >= 450)
    raw_daya = (form_data.get("daya_listrik") or "").strip()
    if raw_daya == "":
        specs["daya_listrik"] = None
    else:
        try:
            daya = int(float(raw_daya))
            if daya < 450 or daya > 200000:
                errors["daya_listrik"] = "Daya listrik harus antara 450 hingga 200.000 VA (atau kosongkan)."
            else:
                specs["daya_listrik"] = daya
        except ValueError:
            errors["daya_listrik"] = "Daya listrik harus berupa angka VA."

    if errors:
        return None, errors
    return specs, {}


# ===========================================================================
# 4. FILE UPLOAD HELPERS
# ===========================================================================

def _allowed_ext(filename: str, allowed_set: set[str]) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_set


def save_uploaded_file(file_storage, dest_dir: Path, allowed_exts: set[str], prefix: str = "") -> str | None:
    if not file_storage or not file_storage.filename:
        return None
    if not _allowed_ext(file_storage.filename, allowed_exts):
        raise ValueError(
            f"Format berkas '{file_storage.filename}' tidak diizinkan. "
            f"Gunakan: {', '.join(sorted(allowed_exts))}."
        )
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_name = secure_filename(file_storage.filename)
    unique_name = f"{prefix}{uuid.uuid4().hex[:12]}_{safe_name}"
    target = dest_dir / unique_name
    file_storage.save(target)
    return unique_name


def compute_price_diff(harga_iklan: float, harga_prediksi: float, threshold: float = 50.0) -> dict:
    """
    Menghitung selisih persentase absolut sebelum pembulatan:
      abs(harga_iklan - harga_prediksi) / harga_prediksi * 100
    Penanda khusus hanya diberikan jika selisih > 50% (tepat 50% TIDAK memperoleh penanda).
    """
    selisih_rupiah = float(harga_iklan) - float(harga_prediksi)
    selisih_persen = abs(selisih_rupiah) / float(harga_prediksi) * 100.0
    arah = "di atas" if selisih_rupiah > 0 else ("di bawah" if selisih_rupiah < 0 else "sama dengan")
    flagged = selisih_persen > threshold
    return {
        "selisih_rupiah": selisih_rupiah,
        "selisih_persen": selisih_persen,
        "arah": arah,
        "flagged": flagged,
    }
