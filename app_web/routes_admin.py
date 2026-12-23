import json
import threading
import uuid
from datetime import datetime
from pathlib import Path
from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)

from auth import current_user, login_required
from db import DatabaseUnavailableError, db_cursor, db_transaction
from helpers import compute_price_diff, validate_house_specs
from ml_service import (
    KPR_CHOICES,
    LEBAR_JALAN_CHOICES,
    MODEL_FILES,
    SERTIFIKAT_CHOICES,
    model_registry,
    train_candidate_models,
)

admin_bp = Blueprint("admin", __name__, url_prefix="/admin")

# Menyimpan kandidat pelatihan per admin session / token
_CANDIDATE_LOCK = threading.Lock()
_CANDIDATES = {}


# ===========================================================================
# HALAMAN 11: ADMIN — VERIFIKASI IKLAN
# ===========================================================================

@admin_bp.route("/verifikasi-iklan", methods=["GET", "POST"])
@login_required("admin")
def verifikasi_iklan():
    user = current_user()

    if request.method == "POST":
        id_iklan = request.form.get("id_iklan", type=int)
        aksi = (request.form.get("aksi") or "").strip()
        catatan = (request.form.get("catatan") or "").strip()

        if not id_iklan or aksi not in {"disetujui", "ditolak"}:
            flash("Permintaan verifikasi tidak valid.", "danger")
            return redirect(url_for("admin.verifikasi_iklan"))

        if aksi == "ditolak" and not catatan:
            flash("Catatan alasan penolakan wajib diisi saat menolak iklan.", "warning")
            return redirect(url_for("admin.verifikasi_iklan"))

        try:
            with db_transaction() as (cur, _):
                cur.execute(
                    "SELECT id_iklan, harga_iklan, status_verifikasi FROM iklan WHERE id_iklan = %s FOR UPDATE",
                    (id_iklan,),
                )
                row = cur.fetchone()
                if not row:
                    abort(404)

                if aksi == "disetujui":
                    cur.execute(
                        """
                        UPDATE iklan
                        SET status_verifikasi = 'disetujui',
                            id_admin = %s,
                            tanggal_verifikasi = NOW(),
                            catatan_verifikasi = %s,
                            tanggal_tayang = COALESCE(tanggal_tayang, NOW())
                        WHERE id_iklan = %s
                        """,
                        (user["id"], catatan or None, id_iklan),
                    )
                else:
                    cur.execute(
                        """
                        UPDATE iklan
                        SET status_verifikasi = 'ditolak',
                            id_admin = %s,
                            tanggal_verifikasi = NOW(),
                            catatan_verifikasi = %s,
                            tanggal_tayang = NULL
                        WHERE id_iklan = %s
                        """,
                        (user["id"], catatan or None, id_iklan),
                    )

                cur.execute(
                    """
                    INSERT INTO riwayat_iklan (id_iklan, aktivitas, harga, status, keterangan)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (
                        id_iklan,
                        f"Verifikasi Admin ({aksi})",
                        row["harga_iklan"],
                        aksi,
                        catatan or f"Iklan {aksi} oleh admin {user['nama']}.",
                    ),
                )
            flash(f"Iklan #{id_iklan} berhasil diubah statusnya menjadi '{aksi}'.", "success")
        except DatabaseUnavailableError as exc:
            flash(str(exc), "danger")

        return redirect(url_for("admin.verifikasi_iklan", status=request.args.get("status", "menunggu")))

    status_filter = request.args.get("status", "menunggu")
    if status_filter not in {"menunggu", "disetujui", "ditolak", "semua"}:
        status_filter = "menunggu"

    items = []
    db_error = None
    try:
        with db_cursor(dictionary=True) as (cur, _):
            sql = """
                SELECT i.*, k.nama_kecamatan, k.wilayah,
                       p.nama AS nama_penjual,
                       a.nama AS nama_agen, a.nama_perusahaan
                FROM iklan i
                JOIN kecamatan k ON k.id_kecamatan = i.id_kecamatan
                LEFT JOIN penjual p ON p.id_penjual = i.id_penjual
                LEFT JOIN agen_properti a ON a.id_agen = i.id_agen
            """
            params = []
            if status_filter != "semua":
                sql += " WHERE i.status_verifikasi = %s"
                params.append(status_filter)
            sql += " ORDER BY i.tanggal_iklan DESC"
            cur.execute(sql, tuple(params))
            items = cur.fetchall()
            threshold = current_app.config["THRESHOLD_SELISIH_PERSEN"]
            for it in items:
                it["diff"] = compute_price_diff(
                    float(it["harga_iklan"]),
                    float(it["harga_prediksi"]),
                    threshold,
                )
    except DatabaseUnavailableError as exc:
        db_error = str(exc)

    return render_template(
        "admin/verifikasi_iklan.html",
        items=items,
        status_filter=status_filter,
        db_error=db_error,
    )


# ===========================================================================
# HALAMAN 12: ADMIN — KELOLA PENGGUNA & DOKUMEN AGEN PRIVAT
# ===========================================================================

@admin_bp.route("/kelola-pengguna", methods=["GET", "POST"])
@login_required("admin")
def kelola_pengguna():
    user = current_user()

    if request.method == "POST":
        id_agen = request.form.get("id_agen", type=int)
        aksi = (request.form.get("aksi") or "").strip()
        catatan = (request.form.get("catatan") or "").strip()

        if not id_agen or aksi not in {"disetujui", "ditolak"}:
            flash("Permintaan verifikasi agen tidak valid.", "danger")
            return redirect(url_for("admin.kelola_pengguna"))

        if aksi == "ditolak" and not catatan:
            flash("Catatan penolakan wajib diisi saat menolak pengajuan agen.", "warning")
            return redirect(url_for("admin.kelola_pengguna"))

        try:
            with db_transaction() as (cur, _):
                cur.execute(
                    """
                    UPDATE agen_properti
                    SET status_verifikasi = %s,
                        id_admin = %s,
                        tanggal_verifikasi = NOW(),
                        catatan_verifikasi = %s
                    WHERE id_agen = %s
                    """,
                    (aksi, user["id"], catatan or None, id_agen),
                )
                if cur.rowcount == 0:
                    abort(404)
            flash(f"Status verifikasi agen #{id_agen} diperbarui menjadi '{aksi}'.", "success")
        except DatabaseUnavailableError as exc:
            flash(str(exc), "danger")
        return redirect(url_for("admin.kelola_pengguna"))

    penjual_list = []
    agen_list = []
    db_error = None
    try:
        with db_cursor(dictionary=True) as (cur, _):
            cur.execute("SELECT id_penjual, nama, email, no_hp, created_at FROM penjual ORDER BY created_at DESC")
            penjual_list = cur.fetchall()
            cur.execute(
                """
                SELECT a.*, adm.nama AS nama_admin_verifikator
                FROM agen_properti a
                LEFT JOIN admin adm ON adm.id_admin = a.id_admin
                ORDER BY FIELD(a.status_verifikasi, 'menunggu', 'disetujui', 'ditolak'), a.created_at DESC
                """
            )
            agen_list = cur.fetchall()
    except DatabaseUnavailableError as exc:
        db_error = str(exc)

    return render_template(
        "admin/kelola_pengguna.html",
        penjual_list=penjual_list,
        agen_list=agen_list,
        db_error=db_error,
    )


@admin_bp.route("/dokumen/<int:id_agen>/<jenis>")
@login_required("admin")
def lihat_dokumen_agen(id_agen, jenis):
    if jenis not in {"ktp", "lisensi"}:
        abort(404)
    with db_cursor(dictionary=True) as (cur, _):
        cur.execute("SELECT foto_ktp, foto_lisensi FROM agen_properti WHERE id_agen = %s", (id_agen,))
        row = cur.fetchone()
        if not row:
            abort(404)
    filename = row["foto_ktp"] if jenis == "ktp" else row["foto_lisensi"]
    private_dir = current_app.config["PRIVATE_DOCS_DIR"]
    if not filename or not (private_dir / filename).exists():
        abort(404)
    return send_from_directory(private_dir, filename)


# ===========================================================================
# HALAMAN 13: ADMIN — KELOLA DATA RUMAH
# ===========================================================================

@admin_bp.route("/kelola-rumah", methods=["GET", "POST"])
@login_required("admin")
def kelola_rumah():
    user = current_user()

    if request.method == "POST":
        aksi = request.form.get("aksi", "tambah")

        if aksi == "impor_terjual":
            id_iklan_list = request.form.getlist("id_iklan")
            if not id_iklan_list:
                flash("Pilih minimal satu iklan terjual untuk diimpor.", "warning")
                return redirect(url_for("admin.kelola_rumah"))
            try:
                imported = 0
                with db_transaction() as (cur, _):
                    for raw_id in id_iklan_list:
                        iid = int(raw_id)
                        cur.execute("SELECT id_rumah FROM rumah WHERE id_iklan = %s", (iid,))
                        if cur.fetchone():
                            continue
                        cur.execute(
                            "SELECT * FROM iklan WHERE id_iklan = %s AND status_penjualan = 'terjual'",
                            (iid,),
                        )
                        ik = cur.fetchone()
                        if not ik:
                            continue
                        tahun_iklan = (ik["tanggal_terjual"] or ik["tanggal_iklan"]).year
                        harga_trans = ik.get("harga_terjual") or ik["harga_iklan"]
                        cur.execute(
                            """
                            INSERT INTO rumah (
                                id_admin, id_kecamatan, id_iklan, harga_rumah, luas_tanah,
                                luas_bangunan, jumlah_kamar_tidur, jumlah_kamar_mandi,
                                jumlah_lantai, lebar_jalan_depan, legalitas, daya_listrik, kpr, tahun, sumber
                            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'iklan_terjual')
                            """,
                            (
                                user["id"], ik["id_kecamatan"], ik["id_iklan"], harga_trans,
                                ik["luas_tanah"], ik["luas_bangunan"], ik["jumlah_kamar_tidur"],
                                ik["jumlah_kamar_mandi"], ik["jumlah_lantai"], ik["lebar_jalan_depan"],
                                ik["legalitas"], ik["daya_listrik"], ik["kpr"], tahun_iklan,
                            ),
                        )
                        imported += 1
                flash(f"Berhasil mengimpor {imported} iklan terjual ke tabel data rumah.", "success")
            except DatabaseUnavailableError as exc:
                flash(str(exc), "danger")
            return redirect(url_for("admin.kelola_rumah"))

        if aksi == "hapus":
            id_rumah = request.form.get("id_rumah", type=int)
            if id_rumah:
                with db_transaction() as (cur, _):
                    cur.execute("DELETE FROM rumah WHERE id_rumah = %s", (id_rumah,))
                flash(f"Data rumah #{id_rumah} dihapus.", "info")
            return redirect(url_for("admin.kelola_rumah"))

        if aksi in {"tambah", "ubah"}:
            id_rumah = request.form.get("id_rumah", type=int)
            id_kecamatan = request.form.get("id_kecamatan", type=int)
            harga_rumah = request.form.get("harga_rumah", type=float)
            tahun = request.form.get("tahun", type=int)
            specs, errs = validate_house_specs(request.form)
            if not id_kecamatan or not harga_rumah or harga_rumah <= 0 or not tahun or errs:
                flash("Periksa kembali seluruh kolom input data rumah.", "danger")
                return redirect(url_for("admin.kelola_rumah"))

            with db_transaction() as (cur, _):
                if aksi == "tambah":
                    cur.execute(
                        """
                        INSERT INTO rumah (
                            id_admin, id_kecamatan, id_iklan, harga_rumah, luas_tanah,
                            luas_bangunan, jumlah_kamar_tidur, jumlah_kamar_mandi,
                            jumlah_lantai, lebar_jalan_depan, legalitas, daya_listrik, kpr, tahun, sumber
                        ) VALUES (%s, %s, NULL, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'input_admin')
                        """,
                        (
                            user["id"], id_kecamatan, harga_rumah,
                            round(specs["luas_tanah"]), round(specs["luas_bangunan"]),
                            specs["jumlah_kamar_tidur"], specs["jumlah_kamar_mandi"],
                            specs["jumlah_lantai"], specs["lebar_jalan_depan"],
                            specs["legalitas"], specs["daya_listrik"], specs["kpr"], tahun,
                        ),
                    )
                    flash("Data rumah baru berhasil ditambahkan.", "success")
                else:
                    cur.execute(
                        """
                        UPDATE rumah SET
                            id_kecamatan = %s, harga_rumah = %s, luas_tanah = %s,
                            luas_bangunan = %s, jumlah_kamar_tidur = %s, jumlah_kamar_mandi = %s,
                            jumlah_lantai = %s, lebar_jalan_depan = %s, legalitas = %s,
                            daya_listrik = %s, kpr = %s, tahun = %s
                        WHERE id_rumah = %s
                        """,
                        (
                            id_kecamatan, harga_rumah,
                            specs["luas_tanah"], specs["luas_bangunan"],
                            specs["jumlah_kamar_tidur"], specs["jumlah_kamar_mandi"],
                            specs["jumlah_lantai"], specs["lebar_jalan_depan"],
                            specs["legalitas"], specs["daya_listrik"], specs["kpr"],
                            tahun, id_rumah,
                        ),
                    )
                    flash(f"Data rumah #{id_rumah} berhasil diperbarui.", "success")
            return redirect(url_for("admin.kelola_rumah"))

    q = (request.args.get("q") or "").strip()
    sumber = request.args.get("sumber", "semua")
    page = max(request.args.get("page", 1, type=int), 1)
    per_page = 30
    offset = (page - 1) * per_page

    rumah_list = []
    total_rows = 0
    sold_candidates = []
    kecamatans = []
    db_error = None

    try:
        with db_cursor(dictionary=True) as (cur, _):
            cur.execute("SELECT id_kecamatan, nama_kecamatan, wilayah FROM kecamatan ORDER BY nama_kecamatan")
            kecamatans = cur.fetchall()

            where_clauses = []
            params = []
            if q:
                where_clauses.append("(k.nama_kecamatan LIKE %s OR CAST(r.tahun AS CHAR) LIKE %s)")
                params.extend([f"%{q}%", f"%{q}%"])
            if sumber == "dataset":
                where_clauses.append("r.sumber = 'dataset_awal'")
            elif sumber == "admin":
                where_clauses.append("r.sumber = 'input_admin'")
            elif sumber == "iklan":
                where_clauses.append("r.sumber = 'iklan_terjual'")

            where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

            cur.execute(
                f"SELECT COUNT(*) AS c FROM rumah r JOIN kecamatan k ON k.id_kecamatan = r.id_kecamatan {where_sql}",
                tuple(params),
            )
            total_rows = int(cur.fetchone()["c"])

            cur.execute(
                f"""
                SELECT r.*, k.nama_kecamatan, k.wilayah
                FROM rumah r
                JOIN kecamatan k ON k.id_kecamatan = r.id_kecamatan
                {where_sql}
                ORDER BY r.id_rumah DESC
                LIMIT %s OFFSET %s
                """,
                tuple(params + [per_page, offset]),
            )
            rumah_list = cur.fetchall()

            cur.execute(
                """
                SELECT i.*, k.nama_kecamatan
                FROM iklan i
                JOIN kecamatan k ON k.id_kecamatan = i.id_kecamatan
                LEFT JOIN rumah r ON r.id_iklan = i.id_iklan
                WHERE i.status_penjualan = 'terjual' AND r.id_rumah IS NULL
                ORDER BY i.tanggal_terjual DESC, i.tanggal_iklan DESC
                """
            )
            sold_candidates = cur.fetchall()
    except DatabaseUnavailableError as exc:
        db_error = str(exc)

    return render_template(
        "admin/kelola_rumah.html",
        rumah_list=rumah_list,
        total_rows=total_rows,
        page=page,
        per_page=per_page,
        q=q,
        sumber=sumber,
        sold_candidates=sold_candidates,
        kecamatans=kecamatans,
        sertifikat_choices=SERTIFIKAT_CHOICES,
        kpr_choices=KPR_CHOICES,
        lebar_jalan_choices=LEBAR_JALAN_CHOICES,
        db_error=db_error,
    )


# ===========================================================================
# HALAMAN 14: ADMIN — KELOLA DATA EKSTERNAL
# ===========================================================================

@admin_bp.route("/kelola-eksternal", methods=["GET", "POST"])
@login_required("admin")
def kelola_eksternal():
    if request.method == "POST":
        id_kecamatan = request.form.get("id_kecamatan", type=int)
        tahun = request.form.get("tahun", type=int)
        jumlah_penduduk = request.form.get("jumlah_penduduk", type=int)
        umk = request.form.get("umk", type=float)
        inflasi = request.form.get("inflasi", type=float)
        nilai_tanah_zona = request.form.get("nilai_tanah_zona", type=float)

        if not all([id_kecamatan, tahun, jumlah_penduduk is not None, umk is not None, inflasi is not None, nilai_tanah_zona is not None]):
            flash("Semua kolom indikator eksternal wajib diisi.", "danger")
            return redirect(url_for("admin.kelola_eksternal", tahun=tahun or 2026))

        try:
            with db_transaction() as (cur, _):
                cur.execute(
                    """
                    INSERT INTO kecamatan_ekonomi
                      (id_kecamatan, tahun, jumlah_penduduk, umk, inflasi, nilai_tanah_zona)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON DUPLICATE KEY UPDATE
                      jumlah_penduduk = VALUES(jumlah_penduduk),
                      umk = VALUES(umk),
                      inflasi = VALUES(inflasi),
                      nilai_tanah_zona = VALUES(nilai_tanah_zona)
                    """,
                    (id_kecamatan, tahun, jumlah_penduduk, umk, inflasi, nilai_tanah_zona),
                )
            flash("Data indikator eksternal berhasil disimpan.", "success")
        except DatabaseUnavailableError as exc:
            flash(str(exc), "danger")
        return redirect(url_for("admin.kelola_eksternal", tahun=tahun))

    tahun_filter = request.args.get("tahun", type=int)
    kecamatans = []
    coverage = []
    rows = []
    missing_kecamatans = []
    db_error = None

    try:
        with db_cursor(dictionary=True) as (cur, _):
            cur.execute("SELECT id_kecamatan, nama_kecamatan, wilayah FROM kecamatan ORDER BY nama_kecamatan")
            kecamatans = cur.fetchall()

            cur.execute(
                """
                SELECT tahun, COUNT(DISTINCT id_kecamatan) AS jumlah_kecamatan
                FROM kecamatan_ekonomi
                GROUP BY tahun
                ORDER BY tahun DESC
                """
            )
            coverage = cur.fetchall()

            if not tahun_filter and coverage:
                tahun_filter = int(coverage[0]["tahun"])
            elif not tahun_filter:
                tahun_filter = datetime.now().year

            cur.execute(
                """
                SELECT ke.*, k.nama_kecamatan, k.wilayah
                FROM kecamatan_ekonomi ke
                JOIN kecamatan k ON k.id_kecamatan = ke.id_kecamatan
                WHERE ke.tahun = %s
                ORDER BY k.nama_kecamatan ASC
                """,
                (tahun_filter,),
            )
            rows = cur.fetchall()
            present_ids = {int(r["id_kecamatan"]) for r in rows}
            missing_kecamatans = [k for k in kecamatans if int(k["id_kecamatan"]) not in present_ids]
    except DatabaseUnavailableError as exc:
        db_error = str(exc)

    return render_template(
        "admin/kelola_eksternal.html",
        tahun_filter=tahun_filter,
        kecamatans=kecamatans,
        coverage=coverage,
        rows=rows,
        missing_kecamatans=missing_kecamatans,
        db_error=db_error,
    )


# ===========================================================================
# HALAMAN 15: ADMIN — PERBARUI MODEL PREDIKSI
# ===========================================================================

@admin_bp.route("/model-prediksi", methods=["GET", "POST"])
@login_required("admin")
def model_prediksi():
    user = current_user()

    if request.method == "POST":
        aksi = request.form.get("aksi", "")
        cand_token = session.get("candidate_model_token")

        if aksi == "latih":
            try:
                # Ambil data rumah baru (yang belum ada di dataset awal / ditambah admin atau impor iklan)
                extra_rows = []
                with db_cursor(dictionary=True) as (cur, _):
                    cur.execute(
                        """
                        SELECT r.*, k.nama_kecamatan, k.wilayah,
                               ke.jumlah_penduduk, ke.umk, ke.inflasi, ke.nilai_tanah_zona
                        FROM rumah r
                        JOIN kecamatan k ON k.id_kecamatan = r.id_kecamatan
                        JOIN kecamatan_ekonomi ke ON ke.id_kecamatan = r.id_kecamatan AND ke.tahun = r.tahun
                        WHERE r.sumber IN ('input_admin', 'iklan_terjual')
                           OR r.id_admin IS NOT NULL
                           OR r.id_iklan IS NOT NULL
                        """
                    )
                    extra_rows = cur.fetchall()

                cand = train_candidate_models(
                    data_train_path=current_app.config["DATA_TRAIN_PATH"],
                    data_test_path=current_app.config["DATA_TEST_PATH"],
                    extra_rumah_rows=extra_rows,
                    candidate_dir=current_app.config["CANDIDATE_MODEL_DIR"],
                )
                token = uuid.uuid4().hex
                with _CANDIDATE_LOCK:
                    _CANDIDATES[token] = cand
                session["candidate_model_token"] = token
                flash("Pelatihan kandidat model selesai! Tinjau hasil evaluasi sebelum menerapkan.", "success")
            except Exception as exc:
                flash(f"Pelatihan kandidat gagal (versi aktif tetap dipertahankan): {exc}", "danger")
            return redirect(url_for("admin.model_prediksi"))

        if aksi == "terapkan":
            with _CANDIDATE_LOCK:
                cand = _CANDIDATES.get(cand_token)
            if not cand:
                flash("Kandidat model tidak ditemukan. Silakan latih kandidat terlebih dahulu.", "warning")
                return redirect(url_for("admin.model_prediksi"))
            try:
                cand_paths = {k: Path(v) for k, v in cand["candidate_paths"].items()}
                cand_params = cand.get("candidate_params", {})
                with db_transaction() as (cur, _):
                    cur.execute("SELECT COALESCE(MAX(versi), 0) + 1 AS next_versi FROM model_prediksi")
                    next_versi = int(cur.fetchone()["next_versi"])
                    cur.execute("UPDATE model_prediksi SET status = 'arsip' WHERE status = 'aktif'")
                    for key, metrics in cand["results"].items():
                        _, filename, _ = MODEL_FILES[key]
                        target_path = f"output/pemodelan/{filename}"
                        param_json = json.dumps(cand_params.get(key, {})) if cand_params.get(key) else None
                        cur.execute(
                            """
                            INSERT INTO model_prediksi
                              (versi, id_admin, algoritma, skenario, tanggal_pelatihan,
                               jumlah_data, jumlah_data_uji, mae, rmse, r2, mape,
                               path_file, parameter, status)
                            VALUES (%s, %s, %s, %s, NOW(), %s, %s, %s, %s, %s, %s, %s, %s, 'aktif')
                            """,
                            (
                                next_versi,
                                user["id"],
                                metrics["Model"],
                                "retrain_admin",
                                cand["jumlah_data"],
                                cand.get("jumlah_test"),
                                round(metrics["MAE"], 2),
                                round(metrics["RMSE"], 2),
                                round(metrics["R2"], 4),
                                round(metrics["MAPE"], 4),
                                target_path,
                                param_json,
                            ),
                        )
                model_registry.apply_candidate_models(cand_paths, cand["results"])
                with _CANDIDATE_LOCK:
                    _CANDIDATES.pop(cand_token, None)
                session.pop("candidate_model_token", None)
                flash("Model kandidat berhasil diterapkan dan langsung aktif melayani prediksi.", "success")
            except Exception as exc:
                flash(f"Gagal menerapkan kandidat model (versi aktif tetap dipertahankan): {exc}", "danger")
            return redirect(url_for("admin.model_prediksi"))

        if aksi == "batalkan":
            with _CANDIDATE_LOCK:
                _CANDIDATES.pop(cand_token, None)
            session.pop("candidate_model_token", None)
            flash("Kandidat model dibatalkan. Versi aktif sebelumnya tetap dipertahankan.", "info")
            return redirect(url_for("admin.model_prediksi"))

    active_models = []
    new_data_count = 0
    db_error = None
    try:
        with db_cursor(dictionary=True) as (cur, _):
            cur.execute("SELECT * FROM model_prediksi WHERE status = 'aktif' ORDER BY id_model ASC")
            active_models = cur.fetchall()
            cur.execute(
                """
                SELECT COUNT(*) AS c FROM rumah
                WHERE sumber IN ('input_admin', 'iklan_terjual')
                   OR id_admin IS NOT NULL
                   OR id_iklan IS NOT NULL
                """
            )
            new_data_count = int(cur.fetchone()["c"])
    except DatabaseUnavailableError as exc:
        db_error = str(exc)

    cand_token = session.get("candidate_model_token")
    with _CANDIDATE_LOCK:
        candidate = _CANDIDATES.get(cand_token) if cand_token else None

    return render_template(
        "admin/model_prediksi.html",
        active_models=active_models,
        new_data_count=new_data_count,
        model_status=model_registry.status(),
        candidate=candidate,
        data_train_exists=current_app.config["DATA_TRAIN_PATH"].exists(),
        data_test_exists=current_app.config["DATA_TEST_PATH"].exists(),
        db_error=db_error,
    )
